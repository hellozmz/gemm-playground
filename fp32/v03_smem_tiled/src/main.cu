// 教学目标：用 shared memory 对 A/B 做分块。
// 技巧：CTA 协作把 global-memory tile 搬入 SMEM，同一 tile 被多个线程重复消费；
// 每轮 K tile 前后必须同步，边界元素写 0，保证非整齐 shape 也正确。
// 重复的 host 驱动、fmaf、边界 launch 与 reference 解释见 v01；线程合并映射见 v02。
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){std::fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1);} } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"cuBLAS %s:%d: %d\n",__FILE__,__LINE__,int(s)); std::exit(1);} } while(0)

struct Options { int m=8192,n=8192,k=8192,warmup=10,iters=20; bool reference=true; };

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

__global__ void init_data(float* p,size_t count,int salt){
  size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
  if(i<count) p[i]=float(int((i*17+salt*13)%31)-15)/16.0f;
}

__global__ void gemm_fp32_v03(const float* A,const float* B,float* C,int M,int N,int K){
  // __shared__ 分配“每个 CTA 一份”的片上 SRAM；同一 block 的 256 个线程可共享，
  // 不同 block 互不可见。两个 16×16 tile 把每个 global 元素复用约 16 次。
  __shared__ float As[16][16];
  __shared__ float Bs[16][16];
  int n=blockIdx.x*blockDim.x+threadIdx.x;
  int m=blockIdx.y*blockDim.y+threadIdx.y;
  float acc=0.0f;
  // K 维每轮推进 16。每个线程各搬 A、B 的一个元素，合起来填满两个 tile。
  for(int k0=0;k0<K;k0+=16){
    int ak=k0+threadIdx.x;
    int bk=k0+threadIdx.y;
    // 越界位置补乘法单位元 0，而不是跳过线程：所有线程仍必须到达同步点。
    As[threadIdx.y][threadIdx.x]=(m<M && ak<K)?A[size_t(m)*K+ak]:0.0f;
    Bs[threadIdx.y][threadIdx.x]=(bk<K && n<N)?B[size_t(bk)*N+n]:0.0f;
    // block barrier：等待所有线程完成 tile 写入，避免读取尚未写好的 SMEM。
    __syncthreads();
    // 编译器展开固定 16 次循环，减少分支/计数开销并暴露指令级并行性。
    #pragma unroll
    for(int k=0;k<16;k++) acc=fmaf(As[threadIdx.y][k],Bs[k][threadIdx.x],acc);
    // 在下一轮覆盖 As/Bs 前，必须确保所有线程已消费完当前 tile。
    __syncthreads();
  }
  if(m<M && n<N) C[size_t(m)*N+n]=acc;
}

float median_ms(const Options& o,const float* A,const float* BT,float* C){
  dim3 block(16,16),grid((o.n+15)/16,(o.m+15)/16);
  for(int i=0;i<o.warmup;i++) gemm_fp32_v03<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); gemm_fp32_v03<<<grid,block>>>(A,BT,C,o.m,o.n,o.k); CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop)); float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop)); times.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(times.begin(),times.end()); return times[times.size()/2];
}

void cublas_ref(cublasHandle_t h,const Options& o,const float* A,const float* BT,float* C){
  float alpha=1.0f,beta=0.0f;
  CUBLAS_CHECK(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,o.n,o.m,o.k,&alpha,BT,o.n,A,o.k,&beta,C,o.n));
}

int main(int argc,char** argv){
  Options o=parse(argc,argv); size_t as=size_t(o.m)*o.k,bs=size_t(o.n)*o.k,cs=size_t(o.m)*o.n;
  float *A,*BT,*C,*R=nullptr; CUDA_CHECK(cudaMalloc(&A,as*sizeof(float))); CUDA_CHECK(cudaMalloc(&BT,bs*sizeof(float))); CUDA_CHECK(cudaMalloc(&C,cs*sizeof(float)));
  init_data<<<(as+255)/256,256>>>(A,as,1); init_data<<<(bs+255)/256,256>>>(BT,bs,2); CUDA_CHECK(cudaDeviceSynchronize());
  float ms=median_ms(o,A,BT,C); double tflops=2.0*o.m*o.n*o.k/(ms*1e9); double max_abs=0.0; bool correct=true;
  if(o.reference){
    CUDA_CHECK(cudaMalloc(&R,cs*sizeof(float))); cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h)); cublas_ref(h,o,A,BT,R); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hc(cs),hr(cs); CUDA_CHECK(cudaMemcpy(hc.data(),C,cs*sizeof(float),cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(hr.data(),R,cs*sizeof(float),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<cs;i++){max_abs=std::max(max_abs,double(std::abs(hc[i]-hr[i]))); if(std::abs(hc[i]-hr[i])>1e-3f+1e-4f*std::abs(hr[i])) correct=false;}
    CUBLAS_CHECK(cublasDestroy(h)); CUDA_CHECK(cudaFree(R));
  }
  std::printf("version,track,dtype,m,n,k,median_ms,tflops,correct,max_abs,optimization\n");
  std::printf("v03_smem_tiled,fp32,fp32,%d,%d,%d,%.6f,%.6f,%s,%.9g,shared_memory_tiling\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
