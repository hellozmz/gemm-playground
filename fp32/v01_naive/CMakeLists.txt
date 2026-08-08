cmake_minimum_required(VERSION 3.24)
project(fp32_v01_naive LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
add_executable(gemm_bench src/main.cu)
target_compile_features(gemm_bench PRIVATE cxx_std_17)
target_compile_options(gemm_bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>)
target_link_libraries(gemm_bench PRIVATE CUDA::cublas)
set_target_properties(gemm_bench PROPERTIES CUDA_ARCHITECTURES 90)

