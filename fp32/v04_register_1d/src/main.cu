// 教学目标：在 SMEM tile 之上加入一维 register blocking。
// 技巧：一个线程计算多个相邻输出，把读取到寄存器的 A/B 值复用多次，
// 用更高 ILP 换取更多寄存器；不要只用 occupancy 高低判断是否更快。
// 基础机制见 v01–v03；本文件重点解释“一线程多输出”和 register reuse。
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

__global__ void gemm_fp32_v04(const float* A,const float* B,float* C,int M,int N,int K){
  // CTA 输出 64 行×16 列；每线程沿 M 方向负责 4 个 C 元素。
  __shared__ float As[64][16];
  __shared__ float Bs[16][16];
  int n=blockIdx.x*blockDim.x+threadIdx.x;
  int m0=blockIdx.y*64+threadIdx.y*4;
  // acc 是 thread-local 数组，编译器通常把它放入寄存器；四个独立累加链提高 ILP。
  float acc[4]={0.0f,0.0f,0.0f,0.0f};
  for(int k0=0;k0<K;k0+=16){
    int ak=k0+threadIdx.x;
    int bk=k0+threadIdx.y;
    #pragma unroll
    for(int i=0;i<4;i++){
      int m=m0+i;
      As[threadIdx.y*4+i][threadIdx.x]=(m<M && ak<K)?A[size_t(m)*K+ak]:0.0f;
    }
    Bs[threadIdx.y][threadIdx.x]=(bk<K && n<N)?B[size_t(bk)*N+n]:0.0f;
    __syncthreads();
    #pragma unroll
    for(int k=0;k<16;k++){
      // B 值只读一次到寄存器 b，随后给该线程负责的 4 行复用。
      float b=Bs[k][threadIdx.x];
      #pragma unroll
      for(int i=0;i<4;i++) acc[i]=fmaf(As[threadIdx.y*4+i][k],b,acc[i]);
    }
    __syncthreads();
  }
  if(n<N){
    #pragma unroll
    for(int i=0;i<4;i++){int m=m0+i;if(m<M) C[size_t(m)*N+n]=acc[i];}
  }
}

float median_ms(const Options& o,const float* A,const float* BT,float* C){
  dim3 block(16,16),grid((o.n+15)/16,(o.m+63)/64);
  for(int i=0;i<o.warmup;i++) gemm_fp32_v04<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); gemm_fp32_v04<<<grid,block>>>(A,BT,C,o.m,o.n,o.k); CUDA_CHECK(cudaEventRecord(stop));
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
  std::printf("v04_register_1d,fp32,fp32,%d,%d,%d,%.6f,%.6f,%s,%.9g,register_blocking_1d\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
