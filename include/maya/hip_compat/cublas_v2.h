#pragma once
// hipBLAS 2.x (ROCm 6.x) only takes hipDataType / hipblasComputeType_t in hipblasGemmEx when HIPBLAS_V2 is defined;
// hipBLAS 3.x (ROCm 7.x) has no legacy signature. Defining it makes both SDKs use the same ABI.
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F   // (tests/iq_set_bench.cu's F16 GEMM)
// (F32 products in TF32 where the GPU has it - maya-hy4's vision attention; on AMD plain F32, the same or better)
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_PEDANTIC HIPBLAS_COMPUTE_32F   // (maya-ik2: FP32 without TF32 - what hipBLAS does anyway)
#define cublasComputeType_t hipblasComputeType_t
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
// cuBLAS' pedantic mode keeps F32 GEMMs in F32 (no TF32); hipBLAS' default math already does (XF32 is opt-in), and
// HIPBLAS_DEFAULT_MATH exists in every hipBLAS the build supports.
#define CUBLAS_PEDANTIC_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
// hipBLAS selects the available matrix instructions with its default algorithm.
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_SUPPORTED HIPBLAS_STATUS_NOT_SUPPORTED
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define cudaDataType hipDataType
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasGemmEx hipblasGemmEx
// (the same argument order: hipDataType operands, hipblasStride strides, hipblasComputeType_t; glm-dsa's prompt MLA)
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define cublasSgemm hipblasSgemm
#define cublasSgemv hipblasSgemv
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasHandle_t hipblasHandle_t
#define cublasSetMathMode hipblasSetMathMode
#define cublasSetStream hipblasSetStream
#if hipblasVersionMajor >= 3
#define cublasSetWorkspace hipblasSetWorkspace
#else
// hipBLAS 2.x (ROCm 6.x) has no workspace setter: it allocates and sizes its own.
inline hipblasStatus_t cublasSetWorkspace(hipblasHandle_t, void*, size_t) { return HIPBLAS_STATUS_SUCCESS; }
#endif
#define cublasStatus_t hipblasStatus_t
