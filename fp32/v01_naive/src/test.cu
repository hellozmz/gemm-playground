
__global__ void fma(const float* a, const float* b, float* c, int M, int N, int K) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    float acc = 0.0f;
    for (int i = 0; i < K; i++) {
        acc += a[m * K + i] * b[i * N + n];
    }
    c[m * N + n] = acc;
}
