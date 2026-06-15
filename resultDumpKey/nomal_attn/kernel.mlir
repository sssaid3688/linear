module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @_unified_attention_3d_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xi32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xi64> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xf32> {tt.divisibility = 16 : i32}, %arg9: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f16
    %c0_i64 = arith.constant 0 : i64
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c15_i32 = arith.constant 15 : i32
    %c512_i64 = arith.constant 512 : i64
    %c128_i32 = arith.constant 128 : i32
    %c64 = arith.constant 64 : index
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c4_i32 = arith.constant 4 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant 0xFF800000 : f32
    %c16_i32 = arith.constant 16 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %cst_2 = arith.constant 1.250000e-01 : f32
    %0 = tensor.empty() : tensor<16xf32>
    %1 = linalg.fill ins(%cst_2 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
    %2 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
    %3 = tensor.empty() : tensor<16xi64>
    %4 = linalg.fill ins(%c0_i64 : i64) outs(%3 : tensor<16xi64>) -> tensor<16xi64>
    %5 = tensor.empty() : tensor<64x16xf16>
    %6 = linalg.fill ins(%cst : f16) outs(%5 : tensor<64x16xf16>) -> tensor<64x16xf16>
    %7 = tensor.empty() : tensor<16x64xf16>
    %8 = linalg.fill ins(%cst : f16) outs(%7 : tensor<16x64xf16>) -> tensor<16x64xf16>
    %9 = tensor.empty() : tensor<64xf32>
    %10 = linalg.fill ins(%cst_0 : f32) outs(%9 : tensor<64xf32>) -> tensor<64xf32>
    %11 = arith.divsi %arg14, %c4_i32 : i32
    %12 = arith.index_cast %arg13 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%12], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %13 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%12], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %14 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %15 = arith.cmpi slt, %arg15, %13 : i32
    %16 = arith.subi %14, %13 : i32
    %17 = arith.addi %16, %arg15 : i32
    %18 = arith.muli %arg14, %c64_i32 : i32
    %19 = arith.muli %arg15, %c512_i32 : i32
    %20 = arith.muli %arg13, %c524288_i32 : i32
    %21 = arith.index_cast %18 : i32 to index
    %22 = arith.index_cast %19 : i32 to index
    %23 = arith.addi %21, %22 : index
    %24 = arith.index_cast %20 : i32 to index
    %25 = arith.addi %23, %24 : index
    %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [%25], sizes: [64], strides: [1] : memref<?xf16> to memref<64xf16, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<64xf16>
    %26 = arith.index_castui %15 : i1 to index
    %27 = arith.muli %26, %c64 : index
    %28 = arith.minsi %27, %c64 : index
    %29 = arith.cmpi slt, %28, %c64 : index
    scf.if %29 {
      linalg.fill ins(%cst : f16) outs(%alloc : memref<64xf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast_4[0] [%28] [1] : memref<64xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    %subview_5 = memref.subview %alloc[0] [%28] [1] : memref<64xf16> to memref<?xf16, strided<[1]>>
    memref.copy %subview, %subview_5 : memref<?xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1]>>
    %30 = bufferization.to_tensor %alloc restrict writable : memref<64xf16>
    %31 = arith.extf %30 : tensor<64xf16> to tensor<64xf32>
    %32 = arith.addi %14, %c15_i32 : i32
    %33 = arith.divsi %32, %c16_i32 : i32
    %34 = arith.muli %arg13, %c1024_i32 : i32
    %35 = arith.extsi %34 : i32 to i64
    %36 = arith.muli %11, %c64_i32 : i32
    %37 = tensor.empty() : tensor<64x16xf32>
    %broadcasted = linalg.broadcast ins(%31 : tensor<64xf32>) outs(%37 : tensor<64x16xf32>) dimensions = [1] 
    %38:3 = scf.for %arg16 = %c0_i32 to %33 step %c1_i32 iter_args(%arg17 = %cst_1, %arg18 = %cst_0, %arg19 = %10) -> (f32, f32, tensor<64xf32>)  : i32 {
      %42 = arith.muli %arg16, %c16_i32 : i32
      %43 = arith.index_cast %42 : i32 to index
      %44 = arith.addi %43, %c16 : index
      %45 = arith.index_cast %14 : i32 to index
      %46 = arith.maxsi %43, %45 : index
      %47 = arith.minsi %44, %46 : index
      %48 = arith.subi %47, %43 : index
      %49 = arith.minsi %48, %c16 : index
      %50 = scf.for %arg20 = %c0 to %49 step %c1 iter_args(%arg21 = %3) -> (tensor<16xi64>) {
        %87 = arith.index_cast %arg20 : index to i32
        %88 = arith.addi %42, %87 : i32
        %89 = arith.divsi %88, %c4_i32 : i32
        %90 = arith.extsi %89 : i32 to i64
        %91 = arith.addi %35, %90 : i64
        %92 = arith.index_cast %91 : i64 to index
        %reinterpret_cast_33 = memref.reinterpret_cast %arg7 to offset: [%92], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
        %93 = memref.load %reinterpret_cast_33[%c0] : memref<1xi64, strided<[1], offset: ?>>
        %inserted_34 = tensor.insert %93 into %arg21[%arg20] : tensor<16xi64>
        scf.yield {DiscreteMemAccess} %inserted_34 : tensor<16xi64>
      } {ExtractedLoadOrStore}
      %extracted_slice_8 = tensor.extract_slice %50[0] [%48] [1] : tensor<16xi64> to tensor<?xi64>
      %inserted_slice = tensor.insert_slice %extracted_slice_8 into %4[0] [%48] [1] : tensor<?xi64> into tensor<16xi64>
      %51 = scf.for %arg20 = %c0 to %c64 step %c1 iter_args(%arg21 = %5) -> (tensor<64x16xf16>) {
        %87 = arith.minsi %49, %c16 : index
        %88 = scf.for %arg22 = %c0 to %87 step %c1 iter_args(%arg23 = %arg21) -> (tensor<64x16xf16>) {
          %89 = arith.index_cast %arg20 : index to i32
          %90 = arith.addi %89, %36 : i32
          %91 = arith.index_cast %arg22 : index to i32
          %92 = arith.addi %42, %91 : i32
          %93 = arith.remsi %92, %c4_i32 : i32
          %94 = arith.muli %93, %c128_i32 : i32
          %95 = arith.addi %90, %94 : i32
          %96 = arith.extsi %95 : i32 to i64
          %extracted_33 = tensor.extract %inserted_slice[%arg22] {DiscreteMemAccess} : tensor<16xi64>
          %97 = arith.muli %extracted_33, %c512_i64 : i64
          %98 = arith.addi %96, %97 : i64
          %99 = arith.index_cast %98 : i64 to index
          %reinterpret_cast_34 = memref.reinterpret_cast %arg3 to offset: [%99], sizes: [1], strides: [1] : memref<?xf16> to memref<1xf16, strided<[1], offset: ?>>
          %100 = memref.load %reinterpret_cast_34[%c0] : memref<1xf16, strided<[1], offset: ?>>
          %inserted_35 = tensor.insert %100 into %arg23[%arg20, %arg22] : tensor<64x16xf16>
          scf.yield {DiscreteMemAccess} %inserted_35 : tensor<64x16xf16>
        } {ExtractedLoadOrStore}
        scf.yield %88 : tensor<64x16xf16>
      } {ExtractedLoadOrStore}
      %extracted_slice_9 = tensor.extract_slice %51[0, 0] [64, %49] [1, 1] : tensor<64x16xf16> to tensor<64x?xf16>
      %inserted_slice_10 = tensor.insert_slice %extracted_slice_9 into %6[0, 0] [64, %49] [1, 1] : tensor<64x?xf16> into tensor<64x16xf16>
      %52 = arith.extf %inserted_slice_10 : tensor<64x16xf16> to tensor<64x16xf32>
      %53 = arith.mulf %broadcasted, %52 : tensor<64x16xf32>
      %54 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
      %reduced = linalg.reduce ins(%53 : tensor<64x16xf32>) outs(%54 : tensor<16xf32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %87 = arith.addf %in, %init : f32
          linalg.yield %87 : f32
        }
      %55 = arith.mulf %reduced, %1 : tensor<16xf32>
      %56 = arith.index_cast %17 : i32 to index
      %57 = arith.addi %56, %c1 : index
      %58 = arith.maxsi %43, %57 : index
      %59 = arith.minsi %44, %58 : index
      %60 = arith.subi %59, %43 : index
      %61 = arith.minsi %60, %48 : index
      %62 = arith.muli %26, %c16 : index
      %63 = arith.minsi %61, %62 : index
      %extracted_slice_11 = tensor.extract_slice %55[0] [%63] [1] : tensor<16xf32> to tensor<?xf32>
      %inserted_slice_12 = tensor.insert_slice %extracted_slice_11 into %2[0] [%63] [1] : tensor<?xf32> into tensor<16xf32>
      %64 = bufferization.alloc_tensor() : tensor<f32>
      %65 = linalg.fill ins(%cst_1 : f32) outs(%64 : tensor<f32>) -> tensor<f32>
      %reduced_13 = linalg.reduce ins(%inserted_slice_12 : tensor<16xf32>) outs(%65 : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %87 = arith.maxnumf %in, %init : f32
          linalg.yield %87 : f32
        }
      %extracted = tensor.extract %reduced_13[] : tensor<f32>
      %66 = tensor.empty() : tensor<1xf32>
      %inserted = tensor.insert %arg17 into %66[%c0] : tensor<1xf32>
      %inserted_14 = tensor.insert %extracted into %66[%c0] : tensor<1xf32>
      %67 = arith.maxnumf %inserted, %inserted_14 : tensor<1xf32>
      %extracted_15 = tensor.extract %67[%c0] : tensor<1xf32>
      %68 = arith.cmpf oeq, %extracted_15, %cst_1 : f32
      %69 = arith.select %68, %cst_0, %extracted_15 : f32
      %inserted_16 = tensor.insert %69 into %66[%c0] : tensor<1xf32>
      %70 = arith.subf %inserted, %inserted_16 : tensor<1xf32>
      %extracted_17 = tensor.extract %70[%c0] : tensor<1xf32>
      %inserted_18 = tensor.insert %extracted_17 into %66[%c0] : tensor<1xf32>
      %71 = math.exp %inserted_18 : tensor<1xf32>
      %extracted_19 = tensor.extract %71[%c0] : tensor<1xf32>
      %72 = linalg.fill ins(%69 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
      %73 = arith.subf %inserted_slice_12, %72 : tensor<16xf32>
      %74 = math.exp %73 : tensor<16xf32>
      %75 = arith.minsi %49, %c16 : index
      %alloc_20 = memref.alloc() : memref<16x64xf16>
      scf.for %arg20 = %c0 to %75 step %c1 {
        %87 = arith.index_cast %arg20 : index to i32
        %88 = arith.addi %42, %87 : i32
        %89 = arith.remsi %88, %c4_i32 : i32
        %90 = arith.muli %89, %c128_i32 : i32
        %extracted_33 = tensor.extract %inserted_slice[%arg20] {DiscreteMemAccess} : tensor<16xi64>
        %91 = arith.muli %extracted_33, %c512_i64 : i64
        %92 = arith.index_cast %36 : i32 to index
        %93 = arith.index_cast %90 : i32 to index
        %94 = arith.addi %92, %93 : index
        %95 = arith.index_cast %91 : i64 to index
        %96 = arith.addi %94, %95 : index
        %reinterpret_cast_34 = memref.reinterpret_cast %arg4 to offset: [%96], sizes: [1, 64], strides: [64, 1] : memref<?xf16> to memref<1x64xf16, strided<[64, 1], offset: ?>>
        %subview_35 = memref.subview %alloc_20[%arg20, 0] [1, 64] [1, 1] : memref<16x64xf16> to memref<1x64xf16, strided<[64, 1], offset: ?>>
        memref.copy %reinterpret_cast_34, %subview_35 : memref<1x64xf16, strided<[64, 1], offset: ?>> to memref<1x64xf16, strided<[64, 1], offset: ?>>
      } {ExtractedLoadOrStore, hivm.parallel_loop}
      %76 = bufferization.to_tensor %alloc_20 restrict writable : memref<16x64xf16>
      %extracted_slice_21 = tensor.extract_slice %76[0, 0] [%49, 64] [1, 1] : tensor<16x64xf16> to tensor<?x64xf16>
      %inserted_slice_22 = tensor.insert_slice %extracted_slice_21 into %8[0, 0] [%49, 64] [1, 1] : tensor<?x64xf16> into tensor<16x64xf16>
      %77 = arith.extf %inserted_slice_22 : tensor<16x64xf16> to tensor<16x64xf32>
      %78 = linalg.fill ins(%extracted_19 : f32) outs(%9 : tensor<64xf32>) -> tensor<64xf32>
      %79 = arith.mulf %arg19, %78 : tensor<64xf32>
      %80 = tensor.empty() : tensor<16x64xf32>
      %broadcasted_23 = linalg.broadcast ins(%74 : tensor<16xf32>) outs(%80 : tensor<16x64xf32>) dimensions = [1] 
      %81 = arith.mulf %broadcasted_23, %77 : tensor<16x64xf32>
      %reduced_24 = linalg.reduce ins(%81 : tensor<16x64xf32>) outs(%10 : tensor<64xf32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %87 = arith.addf %in, %init : f32
          linalg.yield %87 : f32
        }
      %82 = arith.addf %79, %reduced_24 : tensor<64xf32>
      %inserted_25 = tensor.insert %arg18 into %66[%c0] : tensor<1xf32>
      %inserted_26 = tensor.insert %extracted_19 into %66[%c0] : tensor<1xf32>
      %83 = arith.mulf %inserted_25, %inserted_26 : tensor<1xf32>
      %extracted_27 = tensor.extract %83[%c0] : tensor<1xf32>
      %84 = bufferization.alloc_tensor() : tensor<f32>
      %85 = linalg.fill ins(%cst_0 : f32) outs(%84 : tensor<f32>) -> tensor<f32>
      %reduced_28 = linalg.reduce ins(%74 : tensor<16xf32>) outs(%85 : tensor<f32>) dimensions = [0] 
        (%in: f32, %init: f32) {
          %87 = arith.addf %in, %init : f32
          linalg.yield %87 : f32
        }
      %extracted_29 = tensor.extract %reduced_28[] : tensor<f32>
      %inserted_30 = tensor.insert %extracted_27 into %66[%c0] : tensor<1xf32>
      %inserted_31 = tensor.insert %extracted_29 into %66[%c0] : tensor<1xf32>
      %86 = arith.addf %inserted_30, %inserted_31 : tensor<1xf32>
      %extracted_32 = tensor.extract %86[%c0] : tensor<1xf32>
      scf.yield %69, %extracted_32, %82 : f32, f32, tensor<64xf32>
    }
    %39 = linalg.fill ins(%38#1 : f32) outs(%9 : tensor<64xf32>) -> tensor<64xf32>
    %40 = arith.divf %38#2, %39 : tensor<64xf32>
    %reinterpret_cast_6 = memref.reinterpret_cast %arg9 to offset: [%25], sizes: [64], strides: [1] : memref<?xf16> to memref<64xf16, strided<[1], offset: ?>>
    %41 = arith.truncf %40 : tensor<64xf32> to tensor<64xf16>
    %extracted_slice = tensor.extract_slice %41[0] [%28] [1] : tensor<64xf16> to tensor<?xf16>
    %subview_7 = memref.subview %reinterpret_cast_6[0] [%28] [1] : memref<64xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_7 : (tensor<?xf16>, memref<?xf16, strided<[1], offset: ?>>) -> ()
    return
  }
}

