// 教学目标：为 BF16 CUDA-Core 路线加入 SMEM tiling。
// 技巧与 FP32 v03 相同：CTA 合作加载、片上复用、边界补零；仍不使用 Tensor Core，
// 便于证明仅靠缓存复用无法接近 Hopper 的 BF16 Tensor 峰值。
// 通用 CUDA 与 BF16 转换解释见 fp32/v01 和 bf16/v01；本版新增点只有 BF16 SMEM tile。
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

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

__global__ void gemm_bf16_v02(const __nv_bfloat16* A,const __nv_bfloat16* B,__nv_bfloat16* C,int M,int N,int K){
  // SMEM 中仍存 BF16，使两个 16×16 tile 只占 1024 bytes；读取后转 FP32 做 fmaf。
  __shared__ __nv_bfloat16 As[16][16];
  __shared__ __nv_bfloat16 Bs[16][16];
  int n=blockIdx.x*blockDim.x+threadIdx.x;
  int m=blockIdx.y*blockDim.y+threadIdx.y;
  float acc=0.0f;
  for(int k0=0;k0<K;k0+=16){
    int ak=k0+threadIdx.x,bk=k0+threadIdx.y;
    As[threadIdx.y][threadIdx.x]=(m<M&&ak<K)?A[size_t(m)*K+ak]:__float2bfloat16(0.0f);
    Bs[threadIdx.y][threadIdx.x]=(bk<K&&n<N)?B[size_t(bk)*N+n]:__float2bfloat16(0.0f);
    // 所有线程必须无条件到达 barrier；所以边界线程写 0，而不是提前 return。
    __syncthreads();
    #pragma unroll
    for(int k=0;k<16;k++) acc=fmaf(__bfloat162float(As[threadIdx.y][k]),__bfloat162float(Bs[k][threadIdx.x]),acc);
    __syncthreads();
  }
  if(m<M&&n<N) C[size_t(m)*N+n]=__float2bfloat16(acc);
}

float median_ms(const Options& o,const __nv_bfloat16* A,const __nv_bfloat16* BT,__nv_bfloat16* C){
  dim3 block(16,16),grid((o.n+15)/16,(o.m+15)/16);
  for(int i=0;i<o.warmup;i++) gemm_bf16_v02<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); gemm_bf16_v02<<<grid,block>>>(A,BT,C,o.m,o.n,o.k); CUDA_CHECK(cudaEventRecord(stop));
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
  std::printf("v02_smem_tiled,bf16,bf16,%d,%d,%d,%.6f,%.6f,%s,%.9g,shared_memory_tiling\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
