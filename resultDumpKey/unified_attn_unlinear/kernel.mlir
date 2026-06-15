module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @_gather_paged_kv_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xi64> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg6: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c512_i64 = arith.constant 512 : i64
    %c2_i32 = arith.constant 2 : i32
    %c64_i32 = arith.constant 64 : i32
    %c4_i32 = arith.constant 4 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c128_i32 = arith.constant 128 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16777216 = arith.constant 16777216 : index
    %c256 = arith.constant 256 : index
    %c65535_i32 = arith.constant 65535 : i32
    %c256_i32 = arith.constant 256 : i32
    %c0_i64 = arith.constant 0 : i64
    %0 = tensor.empty() : tensor<256xi64>
    %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<256xi64>) -> tensor<256xi64>
    %2 = tensor.empty() : tensor<256xf16>
    %3 = arith.addi %arg10, %c65535_i32 : i32
    %4 = arith.muli %3, %c256_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.addi %5, %c256 : index
    %7 = arith.maxsi %5, %c16777216 : index
    %8 = arith.minsi %6, %7 : index
    %9 = arith.subi %8, %5 : index
    %10 = arith.minsi %9, %c256 : index
    %11 = scf.for %arg13 = %c0 to %10 step %c1 iter_args(%arg14 = %0) -> (tensor<256xi64>) {
      %14 = arith.index_cast %arg13 : index to i32
      %15 = arith.addi %4, %14 : i32
      %16 = arith.divsi %15, %c524288_i32 : i32
      %17 = arith.muli %16, %c1024_i32 : i32
      %18 = arith.extsi %17 : i32 to i64
      %19 = arith.divsi %15, %c128_i32 : i32
      %20 = arith.remsi %19, %c4096_i32 : i32
      %21 = arith.divsi %20, %c4_i32 : i32
      %22 = arith.extsi %21 : i32 to i64
      %23 = arith.addi %18, %22 : i64
      %24 = arith.index_cast %23 : i64 to index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%24], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %25 = memref.load %reinterpret_cast_4[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %inserted = tensor.insert %25 into %arg14[%arg13] : tensor<256xi64>
      scf.yield {DiscreteMemAccess} %inserted : tensor<256xi64>
    } {ExtractedLoadOrStore}
    %extracted_slice = tensor.extract_slice %11[0] [%9] [1] : tensor<256xi64> to tensor<?xi64>
    %inserted_slice = tensor.insert_slice %extracted_slice into %1[0] [%9] [1] : tensor<?xi64> into tensor<256xi64>
    %12 = scf.for %arg13 = %c0 to %10 step %c1 iter_args(%arg14 = %2) -> (tensor<256xf16>) {
      %14 = arith.index_cast %arg13 : index to i32
      %15 = arith.addi %4, %14 : i32
      %16 = arith.remsi %15, %c64_i32 : i32
      %17 = arith.divsi %15, %c64_i32 : i32
      %18 = arith.remsi %17, %c2_i32 : i32
      %19 = arith.muli %18, %c64_i32 : i32
      %20 = arith.addi %16, %19 : i32
      %21 = arith.divsi %15, %c128_i32 : i32
      %22 = arith.remsi %21, %c4096_i32 : i32
      %23 = arith.remsi %22, %c4_i32 : i32
      %24 = arith.muli %23, %c128_i32 : i32
      %25 = arith.addi %20, %24 : i32
      %26 = arith.extsi %25 : i32 to i64
      %extracted = tensor.extract %inserted_slice[%arg13] {DiscreteMemAccess} : tensor<256xi64>
      %27 = arith.muli %extracted, %c512_i64 : i64
      %28 = arith.addi %26, %27 : i64
      %29 = arith.index_cast %28 : i64 to index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [%29], sizes: [1], strides: [1] : memref<?xf16> to memref<1xf16, strided<[1], offset: ?>>
      %30 = memref.load %reinterpret_cast_4[%c0] : memref<1xf16, strided<[1], offset: ?>>
      %inserted = tensor.insert %30 into %arg14[%arg13] : tensor<256xf16>
      scf.yield {DiscreteMemAccess} %inserted : tensor<256xf16>
    } {ExtractedLoadOrStore}
    %extracted_slice_0 = tensor.extract_slice %12[0] [%9] [1] : tensor<256xf16> to tensor<?xf16>
    %13 = scf.for %arg13 = %c0 to %10 step %c1 iter_args(%arg14 = %2) -> (tensor<256xf16>) {
      %14 = arith.index_cast %arg13 : index to i32
      %15 = arith.addi %4, %14 : i32
      %16 = arith.remsi %15, %c64_i32 : i32
      %17 = arith.divsi %15, %c64_i32 : i32
      %18 = arith.remsi %17, %c2_i32 : i32
      %19 = arith.muli %18, %c64_i32 : i32
      %20 = arith.addi %16, %19 : i32
      %21 = arith.divsi %15, %c128_i32 : i32
      %22 = arith.remsi %21, %c4096_i32 : i32
      %23 = arith.remsi %22, %c4_i32 : i32
      %24 = arith.muli %23, %c128_i32 : i32
      %25 = arith.addi %20, %24 : i32
      %26 = arith.extsi %25 : i32 to i64
      %extracted = tensor.extract %inserted_slice[%arg13] {DiscreteMemAccess} : tensor<256xi64>
      %27 = arith.muli %extracted, %c512_i64 : i64
      %28 = arith.addi %26, %27 : i64
      %29 = arith.index_cast %28 : i64 to index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [%29], sizes: [1], strides: [1] : memref<?xf16> to memref<1xf16, strided<[1], offset: ?>>
      %30 = memref.load %reinterpret_cast_4[%c0] : memref<1xf16, strided<[1], offset: ?>>
      %inserted = tensor.insert %30 into %arg14[%arg13] : tensor<256xf16>
      scf.yield {DiscreteMemAccess} %inserted : tensor<256xf16>
    } {ExtractedLoadOrStore}
    %extracted_slice_1 = tensor.extract_slice %13[0] [%9] [1] : tensor<256xf16> to tensor<?xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%5], sizes: [256], strides: [1] : memref<?xf16> to memref<256xf16, strided<[1], offset: ?>>
    %subview = memref.subview %reinterpret_cast[0] [%9] [1] : memref<256xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_0 in writable %subview : (tensor<?xf16>, memref<?xf16, strided<[1], offset: ?>>) -> ()
    %reinterpret_cast_2 = memref.reinterpret_cast %arg6 to offset: [%5], sizes: [256], strides: [1] : memref<?xf16> to memref<256xf16, strided<[1], offset: ?>>
    %subview_3 = memref.subview %reinterpret_cast_2[0] [%9] [1] : memref<256xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_1 in writable %subview_3 : (tensor<?xf16>, memref<?xf16, strided<[1], offset: ?>>) -> ()
    return
  }
}

