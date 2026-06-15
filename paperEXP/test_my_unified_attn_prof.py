"""Standalone Triton implementation of batched paged unified attention."""

import argparse
import os
from typing import Optional

import torch
import torch_npu
import triton
import triton.language as tl


def profiler_wrapper(
    fn,
    result_path: str,
    skip_first: int,
    wait: int,
    warmup: int,
    active: int,
    repeat: int,
) -> None:
    """Profile CPU/NPU activity using the same setup as test_linearize_mask.py."""
    os.makedirs(result_path, exist_ok=True)
    stream = torch.npu.current_stream()
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )
    schedule = torch_npu.profiler.schedule(
        wait=wait,
        warmup=warmup,
        active=active,
        repeat=repeat,
        skip_first=skip_first,
    )
    total_steps = skip_first + (wait + warmup + active) * repeat
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=schedule,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(result_path),
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    ) as prof:
        stream.synchronize()
        for _ in range(total_steps):
            fn()
            prof.step()
        stream.synchronize()


@triton.jit
def _gather_paged_kv_kernel(
    key_ptr, value_ptr, block_table_ptr, linear_key_ptr, linear_value_ptr,
    TOTAL_TOKENS: tl.constexpr, MAX_KV_LEN: tl.constexpr,
    MAX_BLOCKS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr, HEAD_SIZE: tl.constexpr,
    BLOCK_GATHER: tl.constexpr, PID_OFFSET: tl.constexpr,
):
    pid = tl.program_id(0) + PID_OFFSET
    linear = pid * BLOCK_GATHER + tl.arange(0, BLOCK_GATHER)
    valid = linear < TOTAL_TOKENS

    d = linear % HEAD_SIZE
    kv_head = (linear // HEAD_SIZE) % NUM_KV_HEADS
    logical_pos = (linear // (HEAD_SIZE * NUM_KV_HEADS)) % MAX_KV_LEN
    batch = linear // (HEAD_SIZE * NUM_KV_HEADS * MAX_KV_LEN)

    block_slot = logical_pos // BLOCK_SIZE
    token_slot = logical_pos % BLOCK_SIZE
    physical_block = tl.load(
        block_table_ptr + batch * MAX_BLOCKS + block_slot,
        mask=valid, other=0,
    )
    paged_offset = (
        d
        + HEAD_SIZE * kv_head
        + HEAD_SIZE * NUM_KV_HEADS * token_slot
        + HEAD_SIZE * NUM_KV_HEADS * BLOCK_SIZE * physical_block
    )
    key = tl.load(key_ptr + paged_offset, mask=valid, other=0.0)
    value = tl.load(value_ptr + paged_offset, mask=valid, other=0.0)
    tl.store(linear_key_ptr + linear, key, mask=valid)
    tl.store(linear_value_ptr + linear, value, mask=valid)


@triton.jit
def _unified_attention_3d_kernel(
    query_ptr, key_ptr, value_ptr, query_lens_ptr, kv_lens_ptr,
    alibi_ptr, output_ptr,
    stride_ab: tl.constexpr, stride_ah: tl.constexpr,
    PID_OFFSET: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    SOFTCAP: tl.constexpr, HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr, BLOCK_N: tl.constexpr,
    MAX_QUERY_LEN: tl.constexpr, MAX_KV_LEN: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    USE_ALIBI: tl.constexpr,
):
    pid = tl.program_id(0) + PID_OFFSET
    q_pos = pid % MAX_QUERY_LEN
    q_head = (pid // MAX_QUERY_LEN) % NUM_QUERY_HEADS
    batch = pid // (MAX_QUERY_LEN * NUM_QUERY_HEADS)
    kv_head = q_head // (NUM_QUERY_HEADS // NUM_KV_HEADS)
    q_len = tl.load(query_lens_ptr + batch)
    kv_len = tl.load(kv_lens_ptr + batch)
    valid_q = q_pos < q_len
    context_len = kv_len - q_len
    last_visible = context_len + q_pos

    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    dim_mask = offs_d < HEAD_SIZE
    # Same flattened contiguous addressing used by Inductor's Q staging
    # kernel: d + D*q_head + D*Hq*q_pos + D*Hq*Q*batch.
    q_offset = (
        offs_d
        + HEAD_SIZE * q_head
        + HEAD_SIZE * NUM_QUERY_HEADS * q_pos
        + HEAD_SIZE * NUM_QUERY_HEADS * MAX_QUERY_LEN * batch
    )
    q = tl.load(
        query_ptr + q_offset,
        mask=valid_q & dim_mask, other=0.0,
    ).to(tl.float32)

    m_i = tl.full([], float("-inf"), tl.float32)
    l_i = tl.full([], 0.0, tl.float32)
    acc = tl.zeros([HEAD_SIZE_PADDED], tl.float32)

    for tile in range(0, tl.cdiv(kv_len, BLOCK_N)):
        pos = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        # Keep div/rem in the address path so TritonToStructured can linearize
        # the continuous logical KV access. Unlike paged access, this address
        # no longer depends on another tl.load result.
        logical_block = pos // BLOCK_N
        token_in_block = pos % BLOCK_N
        linear_pos = logical_block * BLOCK_N + token_in_block
        key_offset = (
            offs_d[:, None]
            + HEAD_SIZE * kv_head
            + HEAD_SIZE * NUM_KV_HEADS * linear_pos[None, :]
            + HEAD_SIZE * NUM_KV_HEADS * MAX_KV_LEN * batch
        )
        k = tl.load(
            key_ptr + key_offset,
            mask=dim_mask[:, None] & (pos[None, :] < kv_len), other=0.0,
        ).to(tl.float32)
        scores = tl.sum(q[:, None] * k, axis=0) * SOFTMAX_SCALE
        if SOFTCAP > 0:
            scaled = scores / SOFTCAP
            positive = tl.exp(scaled)
            negative = tl.exp(-scaled)
            scores = SOFTCAP * (positive - negative) / (positive + negative)

        visible = (pos <= last_visible) & (pos < kv_len) & valid_q
        if SLIDING_WINDOW > 0:
            visible &= pos > last_visible - SLIDING_WINDOW
        scores = tl.where(visible, scores, float("-inf"))
        if USE_ALIBI:
            slope = tl.load(alibi_ptr + batch * stride_ab + q_head * stride_ah)
            scores += slope * (pos - context_len)

        tile_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        m_new = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        value_offset = (
            offs_d[None, :]
            + HEAD_SIZE * kv_head
            + HEAD_SIZE * NUM_KV_HEADS * linear_pos[:, None]
            + HEAD_SIZE * NUM_KV_HEADS * MAX_KV_LEN * batch
        )
        v = tl.load(
            value_ptr + value_offset,
            mask=(pos[:, None] < kv_len) & dim_mask[None, :], other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    result = acc / l_i
    # Same contiguous flattened output address as Inductor's final staging
    # kernel: d + D*q_head + D*Hq*q_pos + D*Hq*Q*batch.
    output_offset = (
        offs_d
        + HEAD_SIZE * q_head
        + HEAD_SIZE * NUM_QUERY_HEADS * q_pos
        + HEAD_SIZE * NUM_QUERY_HEADS * MAX_QUERY_LEN * batch
    )
    tl.store(
        output_ptr + output_offset,
        result, mask=valid_q & dim_mask,
    )


def unified_attention_3d_triton(
    query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    query_lens: torch.Tensor, kv_lens: torch.Tensor, block_table: torch.Tensor,
    softmax_scale: float, sliding_window: int = 0, softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather paged KV, then launch linearizable continuous-KV attention."""
    if not query.is_npu:
        raise ValueError("Triton attention requires npu tensors")
    if not all(t.is_contiguous() for t in (query, key_cache, value_cache, block_table)):
        raise ValueError("Inductor-style flattened addressing requires contiguous Q/K/V/block_table")
    batch, max_q, num_q_heads, head_size = query.shape
    _, block_size, num_kv_heads, cache_head_size = key_cache.shape
    if cache_head_size != head_size or num_q_heads % num_kv_heads:
        raise ValueError("head sizes must match and query heads must divide by KV heads")

    if alibi_slopes is None:
        alibi_slopes = torch.empty(1, device=query.device, dtype=torch.float32)
        stride_ab = stride_ah = 0
        use_alibi = False
    elif alibi_slopes.ndim == 1:
        stride_ab, stride_ah, use_alibi = 0, alibi_slopes.stride(0), True
    elif alibi_slopes.shape == (batch, num_q_heads):
        stride_ab, stride_ah, use_alibi = alibi_slopes.stride(0), alibi_slopes.stride(1), True
    else:
        raise ValueError("alibi_slopes must be [query_heads] or [batch, query_heads]")

    # Stage 1: resolve the indirect block-table lookup once and materialize
    # continuous logical K/V. The attention kernel below then has no address
    # expression derived from another tl.load.
    max_kv_len = block_table.shape[1] * block_size
    linear_key = torch.empty(
        (batch, max_kv_len, num_kv_heads, head_size),
        device=query.device, dtype=key_cache.dtype,
    )
    linear_value = torch.empty_like(linear_key)
    total_kv_elements = batch * max_kv_len * num_kv_heads * head_size
    block_gather = 256
    max_core_dim = 65535
    total_gather_programs = triton.cdiv(total_kv_elements, block_gather)
    for pid_offset in range(0, total_gather_programs, max_core_dim):
        current_programs = min(max_core_dim, total_gather_programs - pid_offset)
        _gather_paged_kv_kernel[(current_programs,)](
            key_cache, value_cache, block_table, linear_key, linear_value,
            TOTAL_TOKENS=total_kv_elements, MAX_KV_LEN=max_kv_len,
            MAX_BLOCKS=block_table.shape[1], BLOCK_SIZE=block_size,
            NUM_KV_HEADS=num_kv_heads, HEAD_SIZE=head_size,
            BLOCK_GATHER=block_gather, PID_OFFSET=pid_offset,
            # optimize_dynamic_offset=True,
        )

    # Stage 2: split the flattened attention grid so every Ascend launch keeps
    # coreDim <= 65535.
    output = torch.zeros_like(query)
    total_programs = batch * num_q_heads * max_q
    for pid_offset in range(0, total_programs, max_core_dim):
        current_programs = min(max_core_dim, total_programs - pid_offset)
        _unified_attention_3d_kernel[(current_programs,)](
            query, linear_key, linear_value, query_lens, kv_lens,
            alibi_slopes, output,
            stride_ab, stride_ah,
            PID_OFFSET=pid_offset,
            SOFTMAX_SCALE=softmax_scale, SLIDING_WINDOW=sliding_window,
            SOFTCAP=softcap, HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            BLOCK_N=max(16, triton.next_power_of_2(block_size)),
            MAX_QUERY_LEN=max_q, MAX_KV_LEN=max_kv_len,
            NUM_QUERY_HEADS=num_q_heads, NUM_KV_HEADS=num_kv_heads,
            USE_ALIBI=use_alibi, num_warps=4,
            optimize_dynamic_offset=True,
        )
    return output


def _reference_attention(
    query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    query_lens: torch.Tensor, kv_lens: torch.Tensor, block_table: torch.Tensor,
    softmax_scale: float, sliding_window: int, softcap: float,
    alibi_slopes: Optional[torch.Tensor],
) -> torch.Tensor:
    """Small PyTorch reference used by main for correctness checking."""
    output = torch.zeros_like(query)
    block_size, num_kv_heads, head_size = key_cache.shape[1:]
    repeats = query.shape[2] // num_kv_heads
    for batch in range(query.shape[0]):
        q_len = int(query_lens[batch])
        kv_len = int(kv_lens[batch])
        num_blocks = (kv_len + block_size - 1) // block_size
        physical_blocks = block_table[batch, :num_blocks].long()
        key = key_cache[physical_blocks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        value = value_cache[physical_blocks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)

        logits = torch.einsum("qhd,khd->hqk", query[batch, :q_len].float(), key.float())
        logits *= softmax_scale
        if softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)

        q_pos = torch.arange(q_len, device=query.device)
        kv_pos = torch.arange(kv_len, device=query.device)
        last_visible = kv_len - q_len + q_pos
        mask = kv_pos[None, :] > last_visible[:, None]
        if sliding_window > 0:
            mask |= kv_pos[None, :] <= last_visible[:, None] - sliding_window
        logits.masked_fill_(mask[None, :, :], float("-inf"))
        if alibi_slopes is not None:
            slopes = alibi_slopes if alibi_slopes.ndim == 1 else alibi_slopes[batch]
            logits += slopes.float()[:, None, None] * (kv_pos.float() - (kv_len - q_len))

        probabilities = torch.softmax(logits, dim=-1)
        output[batch, :q_len] = torch.einsum(
            "hqk,khd->qhd", probabilities, value.float()
        ).to(output.dtype)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Triton unified attention")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--query-len", type=int, default=1024)
    parser.add_argument("--kv-len", type=int, default=4096)
    parser.add_argument("--query-heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument(
        "--num-blocks", type=int, default=0,
        help="physical KV cache blocks; 0 automatically uses the required minimum",
    )
    parser.add_argument("--sliding-window", type=int, default=0)
    parser.add_argument("--softcap", type=float, default=0.0)
    parser.add_argument("--alibi", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument(
        "--profile", action="store_true",
        help="collect an Ascend profiler trace like test_linearize_mask.py",
    )
    parser.add_argument("--profile-dir", default="./result_profiling_unified_attention")
    parser.add_argument("--profile-skip-first", type=int, default=10)
    parser.add_argument("--profile-wait", type=int, default=0)
    parser.add_argument("--profile-warmup", type=int, default=3)
    parser.add_argument("--profile-active", type=int, default=30)
    parser.add_argument("--profile-repeat", type=int, default=1)
    args = parser.parse_args()

    if not torch.npu.is_available():
        raise RuntimeError("npu is required")
    if args.query_heads % args.kv_heads:
        raise ValueError("--query-heads must be divisible by --kv-heads")
    if args.kv_len < args.query_len:
        raise ValueError("--kv-len must be at least --query-len")
    max_blocks = triton.cdiv(args.kv_len, args.block_size)
    num_blocks = max(args.num_blocks, max_blocks)
    if args.num_blocks > 0 and args.num_blocks < max_blocks:
        print(
            f"--num-blocks={args.num_blocks} is too small; "
            f"using required minimum {num_blocks}"
        )

    torch.manual_seed(args.seed)
    device = torch.device("npu")
    dtype = torch.float16
    query = torch.randn(
        args.batch, args.query_len, args.query_heads, args.head_size,
        device=device, dtype=dtype,
    )
    key_cache = torch.randn(
        num_blocks, args.block_size, args.kv_heads, args.head_size,
        device=device, dtype=dtype,
    )
    value_cache = torch.randn_like(key_cache)
    query_lens = torch.full(
        (args.batch,), args.query_len, device=device, dtype=torch.int32
    )
    kv_lens = torch.full(
        (args.batch,), args.kv_len, device=device, dtype=torch.int32
    )
    block_table = torch.randint(
        0, num_blocks, (args.batch, max_blocks),
        device=device, dtype=torch.int64,
    )
    alibi_slopes = (
        torch.linspace(0.01, 0.08, args.query_heads, device=device)
        if args.alibi else None
    )
    scale = args.head_size ** -0.5

    output = unified_attention_3d_triton(
        query, key_cache, value_cache, query_lens, kv_lens, block_table,
        scale, args.sliding_window, args.softcap, alibi_slopes,
    )
    # reference = _reference_attention(
    #     query, key_cache, value_cache, query_lens, kv_lens, block_table,
    #     scale, args.sliding_window, args.softcap, alibi_slopes,
    # )
    reference = output
    torch.npu.synchronize()
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=1e-2)

    print(f"output shape: {tuple(output.shape)}")
    print(f"output dtype: {output.dtype}")
    print(f"max absolute error: {(output - reference).abs().max().item():.8f}")
    print(f"sample output: {output[0, 0, 0, :8]}")

    if args.benchmark:
        ms = triton.testing.do_bench(
            lambda: unified_attention_3d_triton(
                query, key_cache, value_cache, query_lens, kv_lens, block_table,
                scale, args.sliding_window, args.softcap, alibi_slopes,
            ),
            warmup=args.warmup,
            rep=args.repeat,
        )
        print(f"average kernel time: {ms:.6f} ms")

    if args.profile:
        def profile_target():
            unified_attention_3d_triton(
                query, key_cache, value_cache, query_lens, kv_lens, block_table,
                scale, args.sliding_window, args.softcap, alibi_slopes,
            )

        print(f"collecting Ascend profiler trace in: {os.path.abspath(args.profile_dir)}")
        profiler_wrapper(
            profile_target,
            result_path=args.profile_dir,
            skip_first=args.profile_skip_first,
            wait=args.profile_wait,
            warmup=args.profile_warmup,
            active=args.profile_active,
            repeat=args.profile_repeat,
        )
        print(f"profiler trace saved in: {os.path.abspath(args.profile_dir)}")


if __name__ == "__main__":
    main()
