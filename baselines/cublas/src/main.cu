// 教学用途：该程序提供 cuBLAS/cuBLASLt 性能基线，不属于自写 kernel。
// 必须与教学 kernel 使用相同 M/N/K、dtype、output、FP32 accumulate、alpha=1、beta=0；
// 小 shape 才执行 CPU reference，大 shape 的 validation 明确标记为 not_checked。
// 通用 __global__/线程索引/event/fmaf 概念见 fp32/v01；本文件重点解释模板、
// cuBLAS 与 cuBLASLt 两套 API，以及为什么 baseline 和 correctness reference 不同。
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_OK(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); return 2;} } while(0)
#define CUBLAS_OK(x) do { auto e=(x); if(e!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS %s:%d: %d\n",__FILE__,__LINE__,int(e)); return 2;} } while(0)

// backend 选择传统 cuBLAS 或可显式描述 layout/heuristic/workspace 的 cuBLASLt。
struct Options { std::string backend="cublas", dtype="fp32"; int m=8192,n=8192,k=8192,warmup=5,iters=20; };

static Options parse(int argc, char** argv) {
  Options o;
  for (int i=1;i<argc;i++) {
    auto take=[&](){ if(++i>=argc){fprintf(stderr,"missing value\n");exit(2);} return argv[i]; };
    if(!strcmp(argv[i],"--backend")) o.backend=take();
    else if(!strcmp(argv[i],"--dtype")) o.dtype=take();
    else if(!strcmp(argv[i],"--m")) o.m=atoi(take());
    else if(!strcmp(argv[i],"--n")) o.n=atoi(take());
    else if(!strcmp(argv[i],"--k")) o.k=atoi(take());
    else if(!strcmp(argv[i],"--warmup")) o.warmup=atoi(take());
    else if(!strcmp(argv[i],"--iters")) o.iters=atoi(take());
    else { fprintf(stderr,"unknown option: %s\n",argv[i]); exit(2); }
  }
  return o;
}

// 函数模板让同一初始化逻辑服务 float/BF16；BF16 的显式特化负责正确舍入转换。
template<class T> __global__ void init_kernel(T* p, size_t n, int salt) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) p[i]=T(float((int(i+salt)%7)-3)/8.0f);
}
template<> __global__ void init_kernel<__nv_bfloat16>(__nv_bfloat16* p, size_t n, int salt) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) p[i]=__float2bfloat16(float((int(i+salt)%7)-3)/8.0f);
}

// CPU reference 统一转成 float 做乘加；BF16 使用 CUDA 提供的显式转换函数。
template<class T> static float host_value(T x){ return float(x); }
template<> float host_value(__nv_bfloat16 x){ return __bfloat162float(x); }

template<class T>
int run(const Options& o, cudaDataType type) {
  // run<T> 是完整 benchmark 驱动：T 决定 C++ pointer 类型，cudaDataType 告诉库运行时 dtype。
  size_t na=size_t(o.m)*o.k, nb=size_t(o.k)*o.n, nc=size_t(o.m)*o.n;
  T *A=nullptr,*B=nullptr,*C=nullptr;
  CUDA_OK(cudaMalloc(&A,na*sizeof(T))); CUDA_OK(cudaMalloc(&B,nb*sizeof(T))); CUDA_OK(cudaMalloc(&C,nc*sizeof(T)));
  init_kernel<<<(na+255)/256,256>>>(A,na,1); init_kernel<<<(nb+255)/256,256>>>(B,nb,2); CUDA_OK(cudaMemset(C,0,nc*sizeof(T)));
  float alpha=1.f,beta=0.f; cublasHandle_t blas{}; cublasLtHandle_t lt{};
  CUBLAS_OK(cublasCreate(&blas)); CUBLAS_OK(cublasLtCreate(&lt));
  void* workspace=nullptr; size_t workspace_bytes=64ull<<20; CUDA_OK(cudaMalloc(&workspace,workspace_bytes));

  // cuBLASLt 把“运算”“矩阵 layout”“算法偏好”分为独立 descriptor；这比 cublasGemmEx
  // 参数更多，但允许 heuristic 根据 shape/dtype/workspace 选择生产级 kernel。
  cublasLtMatmulDesc_t op{}; cublasLtMatrixLayout_t la{},lb{},lc{}; cublasLtMatmulPreference_t pref{};
  cublasLtMatmulHeuristicResult_t heuristic{}; int returned=0;
  if(o.backend=="cublaslt") {
    CUBLAS_OK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    CUBLAS_OK(cublasLtMatrixLayoutCreate(&la,type,o.m,o.k,o.m));
    CUBLAS_OK(cublasLtMatrixLayoutCreate(&lb,type,o.k,o.n,o.k));
    CUBLAS_OK(cublasLtMatrixLayoutCreate(&lc,type,o.m,o.n,o.m));
    CUBLAS_OK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_OK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof(workspace_bytes)));
    // 只请求排名第一的候选；returned==0 表示当前合同下没有可实现算法，不能继续测试。
    CUBLAS_OK(cublasLtMatmulAlgoGetHeuristic(lt,op,la,lb,lc,lc,pref,1,&heuristic,&returned));
    if(!returned){fprintf(stderr,"cuBLASLt returned no algorithm\n");return 2;}
  }
  // lambda 统一两种 backend 的 launch，保证 warmup/timing 使用完全相同的调用路径。
  // CUBLAS_COMPUTE_32F 表示 FP32 accumulation；BF16 只改变输入输出存储 dtype。
  auto launch=[&]() -> cublasStatus_t {
    if(o.backend=="cublas") return cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,o.m,o.n,o.k,&alpha,A,type,o.m,B,type,o.k,&beta,C,type,o.m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return cublasLtMatmul(lt,op,&alpha,A,la,B,lb,&beta,C,lc,C,lc,&heuristic.algo,workspace,workspace_bytes,0);
  };
  for(int i=0;i<o.warmup;i++) CUBLAS_OK(launch()); CUDA_OK(cudaDeviceSynchronize());
  cudaEvent_t start,stop; CUDA_OK(cudaEventCreate(&start)); CUDA_OK(cudaEventCreate(&stop));
  // event 包住整个批次再除以 iters，得到的是 mean；因此输出字段明确叫 avg_ms。
  CUDA_OK(cudaEventRecord(start)); for(int i=0;i<o.iters;i++) CUBLAS_OK(launch()); CUDA_OK(cudaEventRecord(stop)); CUDA_OK(cudaEventSynchronize(stop));
  float total_ms=0; CUDA_OK(cudaEventElapsedTime(&total_ms,start,stop)); double ms=total_ms/o.iters;

  bool validation_ran=o.m<=256&&o.n<=256&&o.k<=256;
  bool correct=true; double max_abs=0;
  if(validation_ran){
    // CPU 三重循环是 correctness oracle，不参与正式性能计时；容差适配 BF16 output 舍入。
    std::vector<T> ha(na),hb(nb),hc(nc); CUDA_OK(cudaMemcpy(ha.data(),A,na*sizeof(T),cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(hb.data(),B,nb*sizeof(T),cudaMemcpyDeviceToHost)); CUDA_OK(cudaMemcpy(hc.data(),C,nc*sizeof(T),cudaMemcpyDeviceToHost));
    for(int j=0;j<o.n;j++) for(int i=0;i<o.m;i++) { float ref=0; for(int kk=0;kk<o.k;kk++) ref+=host_value(ha[i+kk*o.m])*host_value(hb[kk+j*o.k]); float got=host_value(hc[i+j*o.m]); double d=std::abs(double(got-ref)); max_abs=std::max(max_abs,d); if(d>0.5+0.02*std::abs(ref)) correct=false; }
  }
  double tflops=2.0*o.m*o.n*o.k/(ms*1e9);
  char const* validation=validation_ran?(correct?"true":"false"):"not_checked";
  printf("version,track,dtype,m,n,k,avg_ms,tflops,validation,max_abs,optimization\n");
  printf("%s_%s,baseline,%s,%d,%d,%d,%.6f,%.6f,%s,%.9g,library_reference\n",o.backend.c_str(),o.dtype.c_str(),o.dtype.c_str(),o.m,o.n,o.k,ms,tflops,validation,validation_ran?max_abs:NAN);
  cublasLtMatmulPreferenceDestroy(pref); cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op); cublasLtDestroy(lt); cublasDestroy(blas); cudaFree(workspace); cudaFree(A);cudaFree(B);cudaFree(C);
  return correct?0:3;
}

// main 只负责验证字符串选项，并把 runtime dtype 分派到对应的模板实例。
int main(int argc,char** argv){ auto o=parse(argc,argv); if(o.backend!="cublas"&&o.backend!="cublaslt"){fprintf(stderr,"backend must be cublas or cublaslt\n");return 2;} if(o.dtype=="fp32") return run<float>(o,CUDA_R_32F); if(o.dtype=="bf16") return run<__nv_bfloat16>(o,CUDA_R_16BF); fprintf(stderr,"dtype must be fp32 or bf16\n"); return 2; }
