module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @_unified_attention_3d_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xi32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.divisibility = 16 : i32}, %arg8: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f16
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c16 = arith.constant 16 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c15_i32 = arith.constant 15 : i32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c262140_i32 = arith.constant 262140 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c8_i32 = arith.constant 8 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %c4_i32 = arith.constant 4 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant 0xFF800000 : f32
    %c16_i32 = arith.constant 16 : i32
    %cst_2 = arith.constant 1.250000e-01 : f32
    %0 = tensor.empty() : tensor<16xf32>
    %1 = linalg.fill ins(%cst_2 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
    %2 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
    %3 = tensor.empty() : tensor<64xf32>
    %4 = linalg.fill ins(%cst_0 : f32) outs(%3 : tensor<64xf32>) -> tensor<64xf32>
    %5 = arith.addi %arg12, %c262140_i32 : i32
    %6 = arith.remsi %5, %c1024_i32 : i32
    %7 = arith.divsi %5, %c1024_i32 : i32
    %8 = arith.remsi %7, %c8_i32 : i32
    %9 = arith.divsi %5, %c8192_i32 : i32
    %10 = arith.divsi %8, %c4_i32 : i32
    %11 = arith.index_cast %9 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %12 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %13 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %14 = arith.cmpi slt, %6, %12 : i32
    %15 = arith.subi %13, %12 : i32
    %16 = arith.addi %15, %6 : i32
    %17 = arith.muli %8, %c64_i32 : i32
    %18 = arith.muli %6, %c512_i32 : i32
    %19 = arith.muli %9, %c524288_i32 : i32
    %20 = arith.index_cast %19 : i32 to index
    %21 = arith.index_cast %17 : i32 to index
    %22 = arith.index_cast %18 : i32 to index
    %23 = arith.addi %21, %22 : index
    %24 = arith.addi %23, %20 : index
    %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [%24], sizes: [64], strides: [1] : memref<?xf16> to memref<64xf16, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<64xf16>
    %25 = arith.index_castui %14 : i1 to index
    %26 = arith.muli %25, %c64 : index
    %27 = arith.minsi %26, %c64 : index
    %28 = arith.cmpi slt, %27, %c64 : index
    scf.if %28 {
      linalg.fill ins(%cst : f16) outs(%alloc : memref<64xf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast_4[0] [%27] [1] : memref<64xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    %subview_5 = memref.subview %alloc[0] [%27] [1] : memref<64xf16> to memref<?xf16, strided<[1]>>
    memref.copy %subview, %subview_5 : memref<?xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1]>>
    %29 = bufferization.to_tensor %alloc restrict writable : memref<64xf16>
    %30 = arith.extf %29 : tensor<64xf16> to tensor<64xf32>
    %31 = arith.addi %13, %c15_i32 : i32
    %32 = arith.divsi %31, %c16_i32 : i32
    %33 = arith.muli %10, %c64_i32 : i32
    %34 = arith.index_cast %33 : i32 to index
    %35 = tensor.empty() : tensor<64x16xf32>
    %broadcasted = linalg.broadcast ins(%30 : tensor<64xf32>) outs(%35 : tensor<64x16xf32>) dimensions = [1] 
    %36:3 = scf.for %arg15 = %c0_i32 to %32 step %c1_i32 iter_args(%arg16 = %cst_1, %arg17 = %cst_0, %arg18 = %4) -> (f32, f32, tensor<64xf32>)  : i32 {
      %40 = arith.muli %arg15, %c16_i32 : i32
      %41 = arith.index_cast %40 : i32 to index
      %42 = arith.divsi %41, %c16 : index
      %43 = arith.muli %42, %c16 : index
      %44 = arith.remsi %41, %c16 : index
      %45 = arith.addi %43, %44 : index
      %46 = arith.muli %45, %c128 : index
      %47 = arith.addi %34, %46 : index
      %48 = arith.addi %47, %20 : index
      %reinterpret_cast_8 = memref.reinterpret_cast %arg3 to offset: [%48], sizes: [16, 64], strides: [128, 1] : memref<?xf16> to memref<16x64xf16, strided<[128, 1], offset: ?>>
      %alloc_9 = memref.alloc() : memref<16x64xf16>
      %49 = arith.addi %41, %c16 : index
      %50 = arith.index_cast %13 : i32 to index
      %51 = arith.maxsi %41, %50 : index
      %52 = arith.minsi %49, %51 : index
      %53 = arith.subi %52, %41 : index
      %54 = arith.minsi %53, %c16 : index
      %55 = arith.cmpi slt, %54, %c16 : index
      scf.if %55 {
        linalg.fill ins(%cst : f16) outs(%alloc_9 : memref<16x64xf16>)
      } {hivm.unlikely_condition}
      %subview_10 = memref.subview %reinterpret_cast_8[0, 0] [%54, 64] [1, 1] : memref<16x64xf16, strided<[128, 1], offset: ?>> to memref<?x64xf16, strided<[128, 1], offset: ?>>
      %subview_11 = memref.subview %alloc_9[0, 0] [%54, 64] [1, 1] : memref<16x64xf16> to memref<?x64xf16, strided<[64, 1]>>
      memref.copy %subview_10, %subview_11 : memref<?x64xf16, strided<[128, 1], offset: ?>> to memref<?x64xf16, strided<[64, 1]>>
      %56 = bufferization.to_tensor %alloc_9 restrict writable : memref<16x64xf16>
      %57 = tensor.empty() : tensor<64x16xf16>
      %transposed = linalg.transpose ins(%56 : tensor<16x64xf16>) outs(%57 : tensor<64x16xf16>) permutation = [1, 0] 
      %58 = arith.extf %transposed : tensor<64x16xf16> to tensor<64x16xf32>
      %59 = arith.mulf %broadcasted, %58 : tensor<64x16xf32>
      %60 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
      %reduced = linalg.reduce ins(%59 : tensor<64x16xf32>) outs(%60 : tensor<16xf32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %92 = arith.addf %in, %init : f32
          linalg.yield %92 : f32
        }
      %61 = arith.mulf %reduced, %1 : tensor<16xf32>
      %62 = arith.index_cast %16 : i32 to index
      %63 = arith.addi %62, %c1 : index
      %64 = arith.maxsi %41, %63 : index
      %65 = arith.minsi %49, %64 : index
      %66 = arith.subi %65, %41 : index
      %67 = arith.minsi %66, %53 : index
      %68 = arith.muli %25, %c16 : index
      %69 = arith.minsi %67, %68 : index
      %extracted_slice_12 = tensor.extract_slice %61[0] [%69] [1] : tensor<16xf32> to tensor<?xf32>
      %inserted_slice = tensor.insert_slice %extracted_slice_12 into %2[0] [%69] [1] : tensor<?xf32> into tensor<16xf32>
      %70 = bufferization.alloc_tensor() : tensor<f32>
      %71 = linalg.fill ins(%cst_1 : f32) outs(%70 : tensor<f32>) -> tensor<f32>
      %reduced_13 = linalg.reduce ins(%inserted_slice : tensor<16xf32>) outs(%71 : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %92 = arith.maxnumf %in, %init : f32
          linalg.yield %92 : f32
        }
      %extracted = tensor.extract %reduced_13[] : tensor<f32>
      %72 = tensor.empty() : tensor<1xf32>
      %inserted = tensor.insert %arg16 into %72[%c0] : tensor<1xf32>
      %inserted_14 = tensor.insert %extracted into %72[%c0] : tensor<1xf32>
      %73 = arith.maxnumf %inserted, %inserted_14 : tensor<1xf32>
      %extracted_15 = tensor.extract %73[%c0] : tensor<1xf32>
      %74 = arith.cmpf oeq, %extracted_15, %cst_1 : f32
      %75 = arith.select %74, %cst_0, %extracted_15 : f32
      %inserted_16 = tensor.insert %75 into %72[%c0] : tensor<1xf32>
      %76 = arith.subf %inserted, %inserted_16 : tensor<1xf32>
      %extracted_17 = tensor.extract %76[%c0] : tensor<1xf32>
      %inserted_18 = tensor.insert %extracted_17 into %72[%c0] : tensor<1xf32>
      %77 = math.exp %inserted_18 : tensor<1xf32>
      %extracted_19 = tensor.extract %77[%c0] : tensor<1xf32>
      %78 = linalg.fill ins(%75 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
      %79 = arith.subf %inserted_slice, %78 : tensor<16xf32>
      %80 = math.exp %79 : tensor<16xf32>
      %reinterpret_cast_20 = memref.reinterpret_cast %arg4 to offset: [%48], sizes: [16, 64], strides: [128, 1] : memref<?xf16> to memref<16x64xf16, strided<[128, 1], offset: ?>>
      %alloc_21 = memref.alloc() : memref<16x64xf16>
      scf.if %55 {
        linalg.fill ins(%cst : f16) outs(%alloc_21 : memref<16x64xf16>)
      } {hivm.unlikely_condition}
      %subview_22 = memref.subview %reinterpret_cast_20[0, 0] [%54, 64] [1, 1] : memref<16x64xf16, strided<[128, 1], offset: ?>> to memref<?x64xf16, strided<[128, 1], offset: ?>>
      %subview_23 = memref.subview %alloc_21[0, 0] [%54, 64] [1, 1] : memref<16x64xf16> to memref<?x64xf16, strided<[64, 1]>>
      memref.copy %subview_22, %subview_23 : memref<?x64xf16, strided<[128, 1], offset: ?>> to memref<?x64xf16, strided<[64, 1]>>
      %81 = bufferization.to_tensor %alloc_21 restrict writable : memref<16x64xf16>
      %82 = arith.extf %81 : tensor<16x64xf16> to tensor<16x64xf32>
      %83 = linalg.fill ins(%extracted_19 : f32) outs(%3 : tensor<64xf32>) -> tensor<64xf32>
      %84 = arith.mulf %arg18, %83 : tensor<64xf32>
      %85 = tensor.empty() : tensor<16x64xf32>
      %broadcasted_24 = linalg.broadcast ins(%80 : tensor<16xf32>) outs(%85 : tensor<16x64xf32>) dimensions = [1] 
      %86 = arith.mulf %broadcasted_24, %82 : tensor<16x64xf32>
      %reduced_25 = linalg.reduce ins(%86 : tensor<16x64xf32>) outs(%4 : tensor<64xf32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %92 = arith.addf %in, %init : f32
          linalg.yield %92 : f32
        }
      %87 = arith.addf %84, %reduced_25 : tensor<64xf32>
      %inserted_26 = tensor.insert %arg17 into %72[%c0] : tensor<1xf32>
      %inserted_27 = tensor.insert %extracted_19 into %72[%c0] : tensor<1xf32>
      %88 = arith.mulf %inserted_26, %inserted_27 : tensor<1xf32>
      %extracted_28 = tensor.extract %88[%c0] : tensor<1xf32>
      %89 = bufferization.alloc_tensor() : tensor<f32>
      %90 = linalg.fill ins(%cst_0 : f32) outs(%89 : tensor<f32>) -> tensor<f32>
      %reduced_29 = linalg.reduce ins(%80 : tensor<16xf32>) outs(%90 : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %92 = arith.addf %in, %init : f32
          linalg.yield %92 : f32
        }
      %extracted_30 = tensor.extract %reduced_29[] : tensor<f32>
      %inserted_31 = tensor.insert %extracted_28 into %72[%c0] : tensor<1xf32>
      %inserted_32 = tensor.insert %extracted_30 into %72[%c0] : tensor<1xf32>
      %91 = arith.addf %inserted_31, %inserted_32 : tensor<1xf32>
      %extracted_33 = tensor.extract %91[%c0] : tensor<1xf32>
      scf.yield %75, %extracted_33, %87 : f32, f32, tensor<64xf32>
    }
    %37 = linalg.fill ins(%36#1 : f32) outs(%3 : tensor<64xf32>) -> tensor<64xf32>
    %38 = arith.divf %36#2, %37 : tensor<64xf32>
    %reinterpret_cast_6 = memref.reinterpret_cast %arg8 to offset: [%24], sizes: [64], strides: [1] : memref<?xf16> to memref<64xf16, strided<[1], offset: ?>>
    %39 = arith.truncf %38 : tensor<64xf32> to tensor<64xf16>
    %extracted_slice = tensor.extract_slice %39[0] [%27] [1] : tensor<64xf16> to tensor<?xf16>
    %subview_7 = memref.subview %reinterpret_cast_6[0] [%27] [1] : memref<64xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_7 : (tensor<?xf16>, memref<?xf16, strided<[1], offset: ?>>) -> ()
    return
  }
}

