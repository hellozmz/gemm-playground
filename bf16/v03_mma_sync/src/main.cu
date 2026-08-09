// 教学目标：第一次切换到 warp-level WMMA/Tensor Core。
// 一个 warp 协同计算 MMA tile，所有 lane 必须一致参与 load/mma/store；
// BF16×BF16 使用 FP32 accumulator，最后显式转换为 BF16 output。
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>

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

__global__ void init_data(__nv_bfloat16* p,size_t count,int salt){
  size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
  if(i<count) p[i]=__float2bfloat16(float(int((i*17+salt*13)%31)-15)/16.0f);
}

__global__ void gemm_bf16_v03_boundary(const __nv_bfloat16* A,const __nv_bfloat16* B,__nv_bfloat16* C,int M,int N,int K){
  int n=blockIdx.x*blockDim.x+threadIdx.x;
  int m=blockIdx.y*blockDim.y+threadIdx.y;
  if(m<M && n<N){
    float acc=0.0f;
    for(int k=0;k<K;k++) acc=fmaf(__bfloat162float(A[size_t(m)*K+k]),__bfloat162float(B[size_t(k)*N+n]),acc);
    C[size_t(m)*N+n]=__float2bfloat16(acc);
  }
}

__global__ void gemm_bf16_v03(const __nv_bfloat16* A,const __nv_bfloat16* B,__nv_bfloat16* C,int M,int N,int K){
  using namespace nvcuda;
  int warp=threadIdx.x/32,lane=threadIdx.x%32;
  int wm=warp/2,wn=warp%2;
  int m0=blockIdx.y*32+wm*16,n0=blockIdx.x*32+wn*16;
  wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> af;
  wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::row_major> bf;
  wmma::fragment<wmma::accumulator,16,16,16,float> cf;
  wmma::fill_fragment(cf,0.0f);
  for(int k0=0;k0<K;k0+=16){
    wmma::load_matrix_sync(af,A+size_t(m0)*K+k0,K);
    wmma::load_matrix_sync(bf,B+size_t(k0)*N+n0,N);
    wmma::mma_sync(cf,af,bf,cf);
  }
  __shared__ float out[4][256];
  wmma::store_matrix_sync(out[warp],cf,16,wmma::mem_row_major);
  __syncwarp();
  for(int idx=lane;idx<256;idx+=32){
    int r=idx/16,c=idx%16;
    C[size_t(m0+r)*N+n0+c]=__float2bfloat16(out[warp][idx]);
  }
}

float median_ms(const Options& o,const __nv_bfloat16* A,const __nv_bfloat16* BT,__nv_bfloat16* C){
  bool aligned=(o.m%16==0&&o.n%16==0&&o.k%16==0);
  dim3 block=aligned?dim3(128):dim3(16,16);
  dim3 grid=aligned?dim3((o.n+31)/32,(o.m+31)/32):dim3((o.n+15)/16,(o.m+15)/16);
  for(int i=0;i<o.warmup;i++){
    if(aligned) gemm_bf16_v03<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
    else gemm_bf16_v03_boundary<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start));
    if(aligned) gemm_bf16_v03<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
    else gemm_bf16_v03_boundary<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop)); float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop)); times.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));
  std::sort(times.begin(),times.end()); return times[times.size()/2];
}

void cublas_ref(cublasHandle_t h,const Options& o,const __nv_bfloat16* A,const __nv_bfloat16* BT,__nv_bfloat16* C){
  float alpha=1.0f,beta=0.0f;
  CUBLAS_CHECK(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,o.n,o.m,o.k,&alpha,BT,CUDA_R_16BF,o.n,A,CUDA_R_16BF,o.k,&beta,C,CUDA_R_16BF,o.n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int main(int argc,char** argv){
  Options o=parse(argc,argv); size_t as=size_t(o.m)*o.k,bs=size_t(o.n)*o.k,cs=size_t(o.m)*o.n;
  __nv_bfloat16 *A,*BT,*C,*R=nullptr; CUDA_CHECK(cudaMalloc(&A,as*sizeof(*A))); CUDA_CHECK(cudaMalloc(&BT,bs*sizeof(*BT))); CUDA_CHECK(cudaMalloc(&C,cs*sizeof(*C)));
  init_data<<<(as+255)/256,256>>>(A,as,1); init_data<<<(bs+255)/256,256>>>(BT,bs,2); CUDA_CHECK(cudaDeviceSynchronize());
  float ms=median_ms(o,A,BT,C); double tflops=2.0*o.m*o.n*o.k/(ms*1e9); double max_abs=0.0; bool correct=true;
  if(o.reference){
    CUDA_CHECK(cudaMalloc(&R,cs*sizeof(*R))); cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h)); cublas_ref(h,o,A,BT,R); CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hc(cs),hr(cs); CUDA_CHECK(cudaMemcpy(hc.data(),C,cs*sizeof(*C),cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaMemcpy(hr.data(),R,cs*sizeof(*R),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<cs;i++){float x=__bfloat162float(hc[i]),y=__bfloat162float(hr[i]);max_abs=std::max(max_abs,double(std::abs(x-y)));if(std::abs(x-y)>0.5f+0.02f*std::abs(y)) correct=false;}
    CUBLAS_CHECK(cublasDestroy(h)); CUDA_CHECK(cudaFree(R));
  }
  std::printf("version,track,dtype,m,n,k,median_ms,tflops,correct,max_abs,optimization\n");
  std::printf("v03_mma_sync,bf16,bf16,%d,%d,%d,%.6f,%.6f,%s,%.9g,wmma_tensor_core\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
