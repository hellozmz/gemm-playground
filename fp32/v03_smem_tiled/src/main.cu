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

struct Options {
  int m=8192,n=8192,k=8192,warmup=10,iters=20;
  bool reference=true;
  bool use_bk_kernel=false;
};

// 当前教学版本在 M、N、K 三个方向都采用 16。把常量命名出来，避免代码中的
// “16”既可能表示线程块尺寸，又可能表示 K 方向每轮处理的元素数。
constexpr int kTileSize=16;

Options parse(int argc,char** argv){
  Options o;
  for(int i=1;i<argc;i++){
    auto next=[&](){if(++i>=argc){std::fprintf(stderr,"missing value\n");std::exit(2);}return std::atoi(argv[i]);};
    if(!std::strcmp(argv[i],"--m")) o.m=next();
    else if(!std::strcmp(argv[i],"--n")) o.n=next();
    else if(!std::strcmp(argv[i],"--k")) o.k=next();
    else if(!std::strcmp(argv[i],"--warmup")) o.warmup=next();
    else if(!std::strcmp(argv[i],"--iters")) o.iters=next();
    else if(!std::strcmp(argv[i],"--kernel")){
      if(++i>=argc){std::fprintf(stderr,"missing kernel name: readable or bk\n");std::exit(2);}
      if(!std::strcmp(argv[i],"readable")) o.use_bk_kernel=false;
      else if(!std::strcmp(argv[i],"bk")) o.use_bk_kernel=true;
      else {std::fprintf(stderr,"unknown kernel: %s (expected readable or bk)\n",argv[i]);std::exit(2);}
    }
    else if(!std::strcmp(argv[i],"--no-reference")) o.reference=false;
    else {std::fprintf(stderr,"unknown argument: %s\n",argv[i]);std::exit(2);}
  }
  return o;
}

__global__ void init_data(float* p,size_t count,int salt){
  size_t i=blockIdx.x*size_t(blockDim.x)+threadIdx.x;
  if(i<count) p[i]=float(int((i*17+salt*13)%31)-15)/16.0f;
}

__global__ void gemm_fp32_v03(const float* matrix_a,
                              const float* matrix_b,
                              float* matrix_c,
                              int row_count_m,
                              int column_count_n,
                              int reduction_size_k){
  // 一个 block 计算 C 的一个 16×16 输出 tile。为计算这个输出 tile，当前 K
  // 分段需要 A 的 [16行M][16列K] 和 B 的 [16行K][16列N]。
  // Shared Memory 是整个 block 共用的临时窗口，下一轮 K 分段会覆盖它们。
  __shared__ float shared_a_tile[kTileSize][kTileSize];
  __shared__ float shared_b_tile[kTileSize][kTileSize];

  // 先给线程在本 tile 中的二维位置命名。后面所有矩阵坐标都由这两个局部
  // 坐标推导，不再让 threadIdx.x/y 在不同语境中反复改变含义。
  const int local_column_in_tile=threadIdx.x;
  const int local_row_in_tile=threadIdx.y;

  // 当前线程最终负责一个 C 元素：C[output_row][output_column]。
  // blockIdx 选择 C 的哪个输出 tile，线程局部坐标选择 tile 中的哪个元素。
  const int output_tile_column_begin=blockIdx.x*kTileSize;
  const int output_tile_row_begin=blockIdx.y*kTileSize;
  const int output_column=output_tile_column_begin+local_column_in_tile;
  const int output_row=output_tile_row_begin+local_row_in_tile;

  // 每个线程拥有自己的累加器。它跨越所有 K tile 保留部分和，最后写入自己
  // 负责的 C[output_row][output_column]。
  float output_value=0.0f;

  // 将完整 K 轴分成 [0,16)、[16,32)...。reduction_tile_begin 是当前
  // K tile 的全局起点；tile_k_offset 才是计算时在 tile 内遍历的 K 偏移。
  for(int reduction_tile_begin=0;
      reduction_tile_begin<reduction_size_k;
      reduction_tile_begin+=kTileSize){
    // 256 个线程协作搬运两个 16×16 tile，每个线程分别搬一个 A 元素和
    // 一个 B 元素。A 的 K 是列坐标，B 的 K 是行坐标。
    const int a_global_row=output_row;
    const int a_global_column_k=reduction_tile_begin+local_column_in_tile;
    const int b_global_row_k=reduction_tile_begin+local_row_in_tile;
    const int b_global_column=output_column;

    // row-major 一维地址 = 行号 × 每行元素数 + 列号：
    // A[M][K] 每行有 K 个元素；B[K][N] 每行有 N 个元素。
    // 越界处补 0，所有线程仍会到达后面的两个同步点。
    shared_a_tile[local_row_in_tile][local_column_in_tile]=
        (a_global_row<row_count_m && a_global_column_k<reduction_size_k)
            ? matrix_a[size_t(a_global_row)*reduction_size_k+a_global_column_k]
            : 0.0f;
    shared_b_tile[local_row_in_tile][local_column_in_tile]=
        (b_global_row_k<reduction_size_k && b_global_column<column_count_n)
            ? matrix_b[size_t(b_global_row_k)*column_count_n+b_global_column]
            : 0.0f;

    // 当前线程计算时还要读取其他线程搬入的元素，因此必须等待 tile 填满。
    __syncthreads();

    // 当前线程取 A tile 中属于 output_row 的一行，以及 B tile 中属于
    // output_column 的一列，完成本轮 16 个乘加。
    #pragma unroll
    for(int tile_k_offset=0;tile_k_offset<kTileSize;tile_k_offset++){
      const float a_value=shared_a_tile[local_row_in_tile][tile_k_offset];
      const float b_value=shared_b_tile[tile_k_offset][local_column_in_tile];
      output_value=fmaf(a_value,b_value,output_value);
    }

    // 防止先完成计算的线程覆盖 Shared Memory，而其他线程仍在读取当前 tile。
    __syncthreads();
  }

  if(output_row<row_count_m && output_column<column_count_n){
    matrix_c[size_t(output_row)*column_count_n+output_column]=output_value;
  }
}

// 重构前的紧凑版本（bk = backup）。它与上面的 gemm_fp32_v03 算法完全相同，
// 特意保留原变量名和表达式，便于把两份代码逐行对照：
//   n  <=> output_column       m  <=> output_row
//   k0 <=> reduction_tile_begin
//   ak <=> a_global_column_k   bk <=> b_global_row_k
//   As <=> shared_a_tile       Bs <=> shared_b_tile
//   acc <=> output_value
__global__ void gemm_fp32_v03_bk(const float* A,const float* B,float* C,int M,int N,int K){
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

void launch_selected_kernel(const Options& o,dim3 grid,dim3 block,
                            const float* A,const float* B,float* C){
  if(o.use_bk_kernel) gemm_fp32_v03_bk<<<grid,block>>>(A,B,C,o.m,o.n,o.k);
  else gemm_fp32_v03<<<grid,block>>>(A,B,C,o.m,o.n,o.k);
}

float median_ms(const Options& o,const float* A,const float* BT,float* C){
  dim3 block(kTileSize,kTileSize),
       grid((o.n+kTileSize-1)/kTileSize,(o.m+kTileSize-1)/kTileSize);
  for(int i=0;i<o.warmup;i++) launch_selected_kernel(o,grid,block,A,BT,C);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times; times.reserve(o.iters);
  for(int i=0;i<o.iters;i++){
    CUDA_CHECK(cudaEventRecord(start)); launch_selected_kernel(o,grid,block,A,BT,C); CUDA_CHECK(cudaEventRecord(stop));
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
  std::printf("v03_smem_tiled%s,fp32,fp32,%d,%d,%d,%.6f,%.6f,%s,%.9g,shared_memory_tiling\n",
              o.use_bk_kernel?"_bk":"",o.m,o.n,o.k,ms,tflops,correct?"true":"false",max_abs);
  CUDA_CHECK(cudaFree(A)); CUDA_CHECK(cudaFree(BT)); CUDA_CHECK(cudaFree(C)); return correct?0:3;
}
