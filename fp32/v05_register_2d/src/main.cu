// 教学目标：二维 register tile + float4 向量化搬运。
// 技巧：每线程维护一个小型 C 子矩阵，提高 A/B 寄存器复用；float4 只在地址和
// 维度满足 16-byte 对齐时走快路径，边界必须回退到标量访问，不能牺牲正确性。
// 基础机制见 v01–v04；本文件重点解释 4×4 register tile 与 16-byte vector load。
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

__global__ void gemm_fp32_v05(const float* A,const float* B,float* C,int M,int N,int K){
  // CTA 输出 64×64；16×16=256 个线程，每线程负责一个 4×4 微块。
  __shared__ float As[64][16];
  __shared__ float Bs[16][64];
  int n0=blockIdx.x*64+threadIdx.x*4;
  int m0=blockIdx.y*64+threadIdx.y*4;
  // 把二维线程号展平，重新分工为协作加载者；每线程搬连续 4 个 float=16 bytes。
  int tid=threadIdx.y*16+threadIdx.x;
  // 16 个 accumulator 增加寄存器占用，但让每次 A/B 寄存器读取产生 16 次 FMA。
  float acc[4][4]={{0.0f}};
  for(int k0=0;k0<K;k0+=16){
    int ar=tid/4,ak4=(tid%4)*4;
    int br=tid/16,bc4=(tid%16)*4;
    int gm=blockIdx.y*64+ar,gk=k0+ak4;
    int gkb=k0+br,gn=blockIdx.x*64+bc4;
    // float4 需要首地址 16-byte 对齐且 4 个元素全在界内；K%4==0 保证每行起点对齐。
    if((K&3)==0 && gm<M && gk+3<K){
      // reinterpret_cast 仅改变指针视图，不做数值转换；一次向量 load 取回 x/y/z/w。
      float4 v=*reinterpret_cast<const float4*>(&A[size_t(gm)*K+gk]);
      As[ar][ak4]=v.x;As[ar][ak4+1]=v.y;As[ar][ak4+2]=v.z;As[ar][ak4+3]=v.w;
    }else{
      // 任一对齐/边界条件不满足就走安全的标量路径，并对越界元素补 0。
      #pragma unroll
      for(int q=0;q<4;q++) As[ar][ak4+q]=(gm<M && gk+q<K)?A[size_t(gm)*K+gk+q]:0.0f;
    }
    if((N&3)==0 && gkb<K && gn+3<N){
      float4 v=*reinterpret_cast<const float4*>(&B[size_t(gkb)*N+gn]);
      Bs[br][bc4]=v.x;Bs[br][bc4+1]=v.y;Bs[br][bc4+2]=v.z;Bs[br][bc4+3]=v.w;
    }else{
      #pragma unroll
      for(int q=0;q<4;q++) Bs[br][bc4+q]=(gkb<K && gn+q<N)?B[size_t(gkb)*N+gn+q]:0.0f;
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<16;k++){
      float av[4],bv[4];
      #pragma unroll
      for(int i=0;i<4;i++) av[i]=As[threadIdx.y*4+i][k];
      #pragma unroll
      for(int j=0;j<4;j++) bv[j]=Bs[k][threadIdx.x*4+j];
      #pragma unroll
      for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++) acc[i][j]=fmaf(av[i],bv[j],acc[i][j]);
      }
    }
    __syncthreads();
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
  for(int i=0;i<o.warmup;i++) gemm_fp32_v05<<<grid,block>>>(A,BT,C,o.m,o.n,o.k);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); gemm_fp32_v05<<<grid,block>>>(A,BT,C,o.m,o.n,o.k); CUDA_CHECK(cudaEventRecord(stop));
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
  std::printf("v05_register_2d,fp32,fp32,%d,%d,%d,%.6f,%.6f,%s,%.9g,register_2d_float4\n",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
