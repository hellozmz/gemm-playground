// 教学目标：最朴素的 FP32 GEMM。一个线程只计算 C 的一个元素，
// K 维数据每次都从全局内存读取，几乎没有数据复用；它是后续优化的可解释基线。
// 观察重点：线程映射会让相邻线程访问 B/C 的地址跨行，访存不合并。
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// CUDA/cuBLAS API 大多返回错误码而不是抛异常。这两个宏在每次调用后立即检查，
// 并打印源码位置；do{...}while(0) 让宏在 if/else 中也表现得像一条语句。
#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1);} } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLAS %s:%d: %d\n",__FILE__,__LINE__,int(s)); std::exit(1);} } while(0)

// 命令行配置：默认跑 8192³；warmup 不计时，用来完成 CUDA lazy initialization、
// JIT/缓存预热和 GPU 升频；iters 是正式采样次数；reference 控制是否做正确性比较。
struct Options { int m=8192,n=8192,k=8192,warmup=10,iters=20; bool reference=true; };

// 把 argv 中的 --m/--n/... 解析到 Options。next lambda 先移动到下一个参数，
// 同时检查用户是否漏写值。非法参数立即退出，避免悄悄用默认值产生错误实验。
Options parse(int argc,char** argv){
  Options o;
  for(int i=1;i<argc;i++){
    auto next=[&](){if(++i>=argc){std::fprintf(stderr,"missing value\n");std::exit(2);}return std::atoi(argv[i]);};
    if(!std::strcmp(argv[i],"--m")) o.m=next();
    else if(!std::strcmp(argv[i],"--n")) o.n=next();
    else if(!std::strcmp(argv[i],"--k")) o.k=next();
    else if(!std::strcmp(argv[i],"--warmup")) o.warmup=next();
    else if(!std::strcmp(argv[i],"--iters")) o.iters=next();
    else if(!std::strcmp(argv[i],"--no-reference")) o.reference=false;
    else {std::fprintf(stderr,"unknown argument: %s\n",argv[i]);std::exit(2);}
  }
  return o;
}

// __global__ 表示“由 CPU(host) 发起、在 GPU(device) 上执行”的 CUDA kernel。
// 它必须通过 <<<grid, block>>> 启动，返回类型必须是 void。这里让大量 GPU 线程
// 并行初始化数组，避免先在 CPU 造数据再经过 PCIe/H2D 拷贝；salt 让 A/B 不完全相同。
__global__ void init_data(float* p,size_t count,int salt){
  // blockIdx.x：当前线程块编号；blockDim.x：每块线程数；threadIdx.x：块内线程编号。
  // 三者组合成覆盖整个一维数组的全局线程编号。
  size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
  // grid 向上取整后，最后一个 block 往往有多余线程；越界线程必须什么都不做。
  if(i<count) p[i]=float(int((i*17+salt*13)%31)-15)/16.0f;
}

// 核心 GEMM kernel：计算 C=A×B，其中 A[M,K]、B[K,N]、C[M,N] 都按 row-major 存储。
// 本版“一线程一输出”：每个线程负责唯一的 C[m,n]，因此线程之间无需同步或原子操作。
// __global__ 的原因同 init_data：它是 CPU 通过 <<<grid,block>>> 启动的 GPU 入口函数；
// 普通 C++ 函数既不能在 GPU 上并行启动，也不能直接使用 blockIdx/threadIdx。
__global__ void gemm_fp32_v01(const float* A,const float* B,float* C,int M,int N,int K){
  // 该版本故意让 threadIdx.x 映射 m、threadIdx.y 映射 n。功能正确，但一个 warp 中
  // 相邻 lane 的 x 连续，于是会跨 A/C 的行访问；v02 将交换映射以获得合并访存。
  int m=blockIdx.x*blockDim.x+threadIdx.x;
  int n=blockIdx.y*blockDim.y+threadIdx.y;
  // grid 使用 ceil(M/16)、ceil(N/16)，边缘 block 会产生 m>=M 或 n>=N 的线程。
  // 若没有这个 guard，这些线程会读写矩阵分配范围之外的地址，造成错误或非法访存。
  // && 表示行、列必须同时有效；不能只检查一个维度。
  if(m<M && n<N){
    float acc=0.0f;
    // 点积：C[m,n] = Σ_k A[m,k] * B[k,n]。
    // fmaf(x,y,z) 是 single-precision fused multiply-add：一次指令语义完成 x*y+z，
    // 中间乘积不先舍入，通常比独立的乘法再加法更快且舍入误差更小。性能计数仍按
    // 1 次乘法 + 1 次加法 = 2 FLOP，所以 GEMM 总工作量约为 2*M*N*K。
    for(int k=0;k<K;k++) acc=fmaf(A[size_t(m)*K+k],B[size_t(k)*N+n],acc);
    // size_t 防止大矩阵的线性下标在 32-bit int 中溢出。
    C[size_t(m)*N+n]=acc;
  }
}

// 只测 kernel steady-state 时间并返回多次样本的中位数。CUDA kernel launch 对 CPU
// 是异步的，所以必须用记录在同一 CUDA stream 上的 event，而不能只包一层 CPU 时钟。
float median_ms(const Options& o,const float* A,const float* BT,float* C){
  // 16×16=256 threads/CTA。加 15 后整除等价于 ceil(dim/16)，边缘由 kernel guard 保护。
  dim3 block(16,16),grid((o.m+15)/16,(o.n+15)/16);
  // <<<grid,block>>> 是 CUDA launch syntax：启动 grid 个 block，每块 block 个线程。
  for(int i=0;i<o.warmup;i++) gemm_fp32_v01<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  // 同步既等待 warmup 完成，也把异步 launch 错误暴露在此处。
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); gemm_fp32_v01<<<grid,block>>>(A,BT,C,o.m,o.n,o.k); CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop)); float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop)); times.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
  // 中位数比单次值或均值更不容易被偶发系统抖动影响。
  std::sort(times.begin(),times.end()); return times[times.size()/2];
}

// 生成可信的 GPU reference。cuBLAS 默认按 column-major 解释矩阵；这里交换 A/BT
// 及 m/n，利用 (A×B)^T=B^T×A^T，在不实际转置数据的情况下得到 row-major C。
// alpha=1、beta=0 对应 C=1*A*B+0*C，和教学 kernel 的数值合同一致。
void cublas_ref(cublasHandle_t h,const Options& o,const float* A,const float* BT,float* C){
  float alpha=1.0f,beta=0.0f;
  CUBLAS_CHECK(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,o.n,o.m,o.k,&alpha,BT,o.n,A,o.k,&beta,C,o.n));
}

// Host 端总控：解析参数→分配显存→初始化→计时→reference 比较→CSV 输出→释放资源。
int main(int argc,char** argv){
  Options o=parse(argc,argv); size_t as=size_t(o.m)*o.k,bs=size_t(o.n)*o.k,cs=size_t(o.m)*o.n;
  // cudaMalloc 返回 device pointer，只能被 GPU kernel/CUDA 库直接解引用。
  float *A,*BT,*C,*R=nullptr; CUDA_CHECK(cudaMalloc(&A,as*sizeof(float))); CUDA_CHECK(cudaMalloc(&BT,bs*sizeof(float))); CUDA_CHECK(cudaMalloc(&C,cs*sizeof(float)));
  init_data<<<(as+255)/256,256>>>(A,as,1); init_data<<<(bs+255)/256,256>>>(BT,bs,2); CUDA_CHECK(cudaDeviceSynchronize());
  // ms 转秒并换算到 10^12 FLOP/s 后，可化简成 2MNK/(ms*1e9)。
  float ms=median_ms(o,A,BT,C); double tflops=2.0*o.m*o.n*o.k/(ms*1e9); double max_abs=0.0; bool correct=true;
  if(o.reference){
    CUDA_CHECK(cudaMalloc(&R,cs*sizeof(float))); cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h)); cublas_ref(h,o,A,BT,R); CUDA_CHECK(cudaDeviceSynchronize());
    // 把待测结果和 reference 从 device 拷回 host，逐元素使用绝对+相对容差比较。
    std::vector<float> hc(cs),hr(cs); CUDA_CHECK(cudaMemcpy(hc.data(),C,cs*sizeof(float),cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(hr.data(),R,cs*sizeof(float),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<cs;i++){max_abs=std::max(max_abs,double(std::abs(hc[i]-hr[i]))); if(std::abs(hc[i]-hr[i])>1e-3f+1e-4f*std::abs(hr[i])) correct=false;}
    CUBLAS_CHECK(cublasDestroy(h)); CUDA_CHECK(cudaFree(R));
  }
  std::printf("version,track,dtype,m,n,k,median_ms,tflops,correct,max_abs,optimization\n");
  std::printf("v01_naive,fp32,fp32,%d,%d,%d,%.6f,%.6f,%s,%.9g,naive_uncoalesced\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
