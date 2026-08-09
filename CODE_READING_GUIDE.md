# 源码阅读顺序与首次概念索引

本项目采用“首次出现详细解释、后续版本只解释新增机制”的注释策略。不要从 v08 倒着读；按下面顺序才能把 CUDA 基础、内存优化和 Hopper Tensor Core 串起来。

| 首次出现 | 应掌握的概念 |
|---|---|
| `fp32/v01_naive` | host/device、`__global__`、launch syntax、线程索引、边界 guard、row-major、`fmaf`、CUDA event、cuBLAS reference |
| `fp32/v02_coalesced` | warp 连续 lane、row/column 线程映射、global-memory coalescing |
| `fp32/v03_smem_tiled` | `__shared__`、CTA 协作加载、K tiling、补零、`__syncthreads()`、loop unroll |
| `fp32/v04_register_1d` | 一线程多输出、register blocking、ILP、寄存器/occupancy 权衡 |
| `fp32/v05_register_2d` | 4×4 register tile、`float4`、16-byte alignment、标量 fallback |
| `fp32/v06_double_buffer` | `__device__`、`__forceinline__`、`cp.async` 风格复制、commit/wait、双缓冲 |
| `bf16/v01_naive` | BF16 存储、BF16↔FP32 转换、BF16 数据不等于 Tensor Core 执行 |
| `bf16/v02_smem_tiled` | BF16 SMEM tile 与 FP32 CUDA Core accumulator |
| `bf16/v03_mma_sync` | warp-level WMMA、fragment、Tensor Core MMA、aligned 主路径与 boundary fallback |
| `bf16/v04_wgmma` | CuTe Tensor/layout、128-thread warpgroup、WGMMA fence/commit/wait、三阶段 `cp.async` |
| `bf16/v05_tma` | TMA descriptor、transaction barrier、producer/consumer、phase bit、PipelineState |
| `bf16/v06_pipeline4` | stage 深度和 SMEM/驻留 CTA 的反向关系，如何保留负优化 |
| `bf16/v07_warp_specialized` | CUTLASS Collective Builder、mainloop/epilogue、warp specialization、persistent scheduler |
| `bf16/v08_scheduler_tuned` | raster order、CTA swizzle、L2 locality 与受控 sweep |
| `baselines/cublas` | cuBLAS vs cuBLASLt、descriptor、heuristic、workspace、baseline 与 reference 的区别 |

每个 `main.cu` 顶部先说明本版教学目标和函数地图；函数内部只在首次出现或容易误解的位置解释“为什么”，而不是逐行复述语法。
