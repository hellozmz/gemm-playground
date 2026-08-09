// 教学目标：用 cp.async 风格的异步拷贝和双缓冲覆盖 K-loop 的数据搬运延迟。
// 技巧：stage 0 计算时预取 stage 1，随后交换读写缓冲；commit/wait 与
// __syncthreads() 的顺序是正确性的关键。异步流水会增加 SMEM/寄存器压力。
// 基础机制见 v01–v05；本文件只重点解释 device helper、cp.async 与 ping-pong stage。
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>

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

// __device__ 表示只能由 GPU 代码调用，不能直接从 CPU 启动；__forceinline__ 要求编译器
// 尽量把函数体嵌入调用点，消除这个 K-loop 热路径上的函数调用开销。
// load_stage 负责把一个 K tile 放入指定的 ping-pong SMEM stage，不负责计算。
__device__ __forceinline__ void load_stage(float As[2][64][16],float Bs[2][16][64],int stage,const float* A,const float* B,int M,int N,int K,int k0){
  int tid=threadIdx.y*16+threadIdx.x;
  int ar=tid/4,ak4=(tid%4)*4,br=tid/16,bc4=(tid%16)*4;
  int gm=blockIdx.y*64+ar,gk=k0+ak4,gkb=k0+br,gn=blockIdx.x*64+bc4;
  // __pipeline_memcpy_async 请求 global→shared 的 16-byte 异步复制；发出后线程可继续工作。
  if((K&3)==0 && gm<M && gk+3<K) __pipeline_memcpy_async(&As[stage][ar][ak4],&A[size_t(gm)*K+gk],16);
  else for(int q=0;q<4;q++) As[stage][ar][ak4+q]=(gm<M && gk+q<K)?A[size_t(gm)*K+gk+q]:0.0f;
  if((N&3)==0 && gkb<K && gn+3<N) __pipeline_memcpy_async(&Bs[stage][br][bc4],&B[size_t(gkb)*N+gn],16);
  else for(int q=0;q<4;q++) Bs[stage][br][bc4+q]=(gkb<K && gn+q<N)?B[size_t(gkb)*N+gn+q]:0.0f;
  // 把此前发出的异步 copy 提交为一个可等待的批次。
  __pipeline_commit();
}

__global__ void gemm_fp32_v06(const float* A,const float* B,float* C,int M,int N,int K){
  __shared__ float As[2][64][16];
  __shared__ float Bs[2][16][64];
  int n0=blockIdx.x*64+threadIdx.x*4;
  int m0=blockIdx.y*64+threadIdx.y*4;
  float acc[4][4]={{0.0f}};
  // Prologue：先填 stage 0，否则第一次计算没有可消费的数据。
  load_stage(As,Bs,0,A,B,M,N,K,0);
  // wait_prior(0) 等到所有已提交批次完成；随后 block barrier 确保整个 CTA 都可见。
  __pipeline_wait_prior(0); __syncthreads();
  int stage=0;
  for(int k0=0;k0<K;k0+=16){
    bool has_next=k0+16<K;
    // 当前 stage 计算前，先向另一个 stage 发出下一 tile 的复制，实现 copy/compute overlap。
    if(has_next) load_stage(As,Bs,stage^1,A,B,M,N,K,k0+16);
    #pragma unroll
    for(int k=0;k<16;k++){
      float av[4],bv[4];
      #pragma unroll
      for(int i=0;i<4;i++) av[i]=As[stage][threadIdx.y*4+i][k];
      #pragma unroll
      for(int j=0;j<4;j++) bv[j]=Bs[stage][k][threadIdx.x*4+j];
      #pragma unroll
      for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++) acc[i][j]=fmaf(av[i],bv[j],acc[i][j]);
      }
    }
    __syncthreads();
    // 消费完当前 tile 后等待下一 tile，就绪后翻转 0↔1；不能提前覆盖仍在使用的 stage。
    if(has_next){__pipeline_wait_prior(0);__syncthreads();stage^=1;}
  }
  #pragma unroll
  for(int i=0;i<4;i++){
    int m=m0+i;
    if((N&3)==0 && m<M && n0+3<N){
      float4 v{acc[i][0],acc[i][1],acc[i][2],acc[i][3]};
      *reinterpret_cast<float4*>(&C[size_t(m)*N+n0])=v;
    }else if(m<M){
      #pragma unroll
      for(int j=0;j<4;j++) if(n0+j<N) C[size_t(m)*N+n0+j]=acc[i][j];
    }
  }
}

float median_ms(const Options& o,const float* A,const float* BT,float* C){
  dim3 block(16,16),grid((o.n+63)/64,(o.m+63)/64);
  for(int i=0;i<o.warmup;i++) gemm_fp32_v06<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); gemm_fp32_v06<<<grid,block>>>(A,BT,C,o.m,o.n,o.k); CUDA_CHECK(cudaEventRecord(stop));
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
  std::printf("v06_double_buffer,fp32,fp32,%d,%d,%d,%.6f,%.6f,%s,%.9g,async_double_buffer\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
