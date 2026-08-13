#include <cuda_runtime.h>
#include <cmath>
#include <vector>

__global__ void gemm_v3(const float* A, const float* B, float* C, int M, int N, int K) {
    int mRow = blockIdx.y * blockDim.y + threadIdx.y;
    int nCol = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int local_row = threadIdx.y;
        int local_col = threadIdx.x;
        // 数据搬移到shared memory
        As[local_row][local_col] = (mRow < M && k0 + local_col < K)
                                   ? A[mRow * K + (k0 + local_col)]
                                   : 0.0f;
        Bs[local_row][local_col] = (k0 + local_row < K && nCol < N)
                                    ? B[(k0 + local_row) * N + nCol]
                                    : 0.0f;
        __syncthreads();

        // 计算逻辑
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(As[local_row][k], Bs[k][local_col], acc);
        }
        __syncthreads();
    }
    if (mRow < M && nCol < N) {
        C[mRow * N + nCol] = acc;
    }
}

int main() {
    int M = 1024;
    int N = 1024;
    int K = 1024;
    dim3 blockDim(16, 16);
    dim3 gridDim((N + 15) / 16, (M + 15) / 16);
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    cudaMalloc(&A, M * K * sizeof(float));
    cudaMalloc(&B, K * N * sizeof(float));
    cudaMalloc(&C, M * N * sizeof(float));

    std::vector<float> A_host(size_t(M) * K);
    std::vector<float> B_host(size_t(K) * N);
    std::vector<float> C_host(size_t(M) * N);

    for (size_t i = 0; i < A_host.size(); ++i) {
        A_host[i] = static_cast<float>(i % 7);
    }

    for (size_t i = 0; i < B_host.size(); ++i) {
        B_host[i] = static_cast<float>(i % 5);
    }
    cudaMemcpy(A, A_host.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B, B_host.data(), K * N * sizeof(float), cudaMemcpyHostToDevice);

    gemm_v3<<<gridDim, blockDim>>>(A, B, C, M, N, K);
    cudaMemcpy(C_host.data(), C, M * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    return 0;
}
