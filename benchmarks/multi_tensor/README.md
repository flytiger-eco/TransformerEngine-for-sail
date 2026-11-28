# MultiTensorApply 在 ZW-M890P 上的执行与测量

基线为 `origin/v2.18-SAIL` 的 `a56ba8ba`。实验使用 ZW-M890P、CUDA 13.0 兼容 SDK、ACU v2.2.1_20261030 和 PPU PyTorch 2.10.0。各版从同一工作树构建，保留独立的核心库，以便逐版重跑。

## 执行流程

1. PyTorch 的 `MultiTensorApply` 取出 DTensor 的本地分片，校验列表长度，按第一列的有效槽位同步过滤空张量。默认 chunk 为 65,536 个元素。C++ 扩展把 ATen 张量包装成 TE 句柄，在当前 CUDA stream 上调用 C API。
2. C API 把句柄转换为按角色排列的指针列表。各算子选择 dtype 对应的 functor，然后调用公共模板。Host 把张量地址、元素数、block 对应的张量槽位和 chunk 序号写入按值传给 kernel 的元数据。
3. 每个 block 处理一个 chunk。一批最多 320 个 block，张量个数还受列表深度限制，深度 1 到 6 的上限依次为 110、64、48、36、30、24。单个张量跨批时，其地址、大小及可选的 FP8 信息移到下一批的首槽，chunk 序号继续递增。
4. Scale 按元素乘以标量或 device 上的缩放值，并在输入出现非有限值时置位。L2 和 Unscale L2 先分块归约，再由 cleanup 汇总，输出缓冲区的布局依赖 320 个 block 上限。ComputeScale 处理 amax 和量化尺度。Adam、SGD 更新参数与状态，部分 Adam 路径还携带 master weight 或 FP8 元数据。

## 对照方法

`scale_bench.cpp` 直接调用生产 C API。它在计时前创建句柄、填充变化的有限数值并预热五次。在 31 批、每批五次提交中分别取批中位数。计时从第一次提交开始，`submit_us` 截至最后一次 API 返回，`elapsed_us` 截至设备同步完成，均换算为每次调用的微秒数。该口径包含 host 打包和 launch，不包含 Python 包装。重复使用缓冲区，缓存状态与训练负载可能不同。

在工作树根目录执行下列命令。第二个参数使用尚不存在的目录，父目录需已创建。先按环境要求取得空闲卡的 profiling 计数器。脚本对六个单次 launch 的形状分别跳过五次预热，采集第六次匹配 kernel 的 ACU full 报告和原始 CSV。对多次 launch 的边界形状用同步计时覆盖整个调用。

```bash
CUDA_VISIBLE_DEVICES=0 taskset -c 100 bash benchmarks/multi_tensor/profile_scale.sh \
  /path/to/built/core-library-directory build/multi-tensor-evidence/base
python -m pytest -q tests/pytorch/test_multi_tensor.py tests/pytorch/test_fused_optimizer.py
```

## 基线精度校准

原始 UT 在 `force_pow_2_scales=True`、epsilon 为零时报告精确比较失败。固定随机种子 314，用 600,000 个 amax 对照 CPU FP64 除法并舍入到 FP32，基线 kernel 的 scale、scale_inv 在普通和二次幂两种模式均逐元素一致。PPU 上 FP32 `ldexp(1, 17)` 却产生 131071.9921875，数学值为 131072。遍历正常 FP32 的指数范围 −126 到 127，用 FP64 执行 ldexp 再转为 FP32，254 个结果均与 CPU 一致。

参考实现据此改用 FP64 重建二次幂，再转回原 dtype。原 UT 的零容差和 kernel 数学逻辑均保留。用基线二进制重新运行整个 `test_multi_tensor.py`，结果为 1968 passed、822 skipped。跳过项包括原套件显式跳过的 dtype／原地组合和设备能力条件。

## 第一步：减少公共 launcher 的主机打包开销

C API 转换前已知外层和内层的长度。按该长度分配指针列表，launcher 通过 const 引用读取，且每个张量仅调用一次 `numel()`。这省去了逐次扩容、整组指针的第二份副本和一次逻辑形状计算。批次边界、kernel 参数和 float 运算次序保持一致，因此预期变化应集中在 host 提交耗时。

| FP32 张量列表 | 基线提交 µs | 本步提交 µs | 基线同步总耗时 µs | 本步同步总耗时 µs |
|---|---:|---:|---:|---:|
| 1 × 1 | 1.334 | 1.350 | 8.378 | 8.492 |
| 64 × 32 | 2.348 | 2.122 | 8.836 | 8.782 |
| 1024 × 32 | 33.948 | 31.092 | 123.843 | 123.766 |

64 和 1024 个小张量的提交耗时分别降低 9.6% 和 8.4%。同步总耗时主要受设备执行限制。六组 ACU 的 grid、动态指令数、向量 load/store 次数均逐项相同。最短 kernel 的单次 ACU 时间从 8.00 到 9.90 µs，普通同步计时为 8.836 到 8.782 µs，因此不将该 ACU 时间波动归入优化收益。修正参考值后，两份完整 UT 文件合计 1999 passed、824 skipped。

各版本的 11 组普通计时和 6 组 ACU 指标见 [实测 CSV](results/zw-m890p.csv)。`acu_ns` 为单次采集时间，load/store 次数使用 ACU 的向量内存指令计数，字节数为 LSU 侧访问字节。完整报告留在本工作树的 `build/multi-tensor-evidence/{base,host}`。

## 第二步：按当前 chunk 的有效范围向量化 Scale

旧路径用“整个张量剩余长度是 4 的倍数”决定是否做向量访存。对于长度 1,048,577、chunk 为 65,536 的张量，这会使前面 16 个完整 chunk 也逐元素访存。新路径先用 64 位偏移定位当前 chunk，在输入和输出地址都对齐时，每次处理 4 个元素，最后 0–3 个元素由对应线程单独处理。任一指针未对齐时，保留有界的标量路径。标量 scale 和 device scale 共用实现。每个输入仍转为 FP32 后相乘，溢出标志检查原输入的有限性。

| 形状与 dtype | 上一步 → 本步 ACU µs | 每侧 load/store 指令 | 普通同步 µs |
|---|---:|---:|---:|
| 16 × 65,536 BF16→FP32 | 26.38 → 25.87 | 8192 → 8192 | 19.084 → 19.068 |
| 16 × 65,537 BF16→FP32 | 37.34 → 25.76 | 32,784 → 8208 | 27.206 → 18.984 |
| 同上，输入输出偏移 1 个元素 | 37.90 → 36.52 | 32,784 → 32,784 | 27.244 → 26.318 |
| 16 × 1,048,577 FP16→FP16 | 64.35 → 45.82 | 524,304 → 131,088 | 66.624 → 47.608 |
| 同形 FP32→FP32 | 74.48 → 73.16 | 524,304 → 131,088 | 78.340 → 76.402 |

对齐奇数长度的 load/store 指令数接近原来的四分之一，LSU 访问字节数相同。FP32 大张量同样减少了指令，时间只改善约 2%，因此不能把指令降幅直接当作加速比。小张量 64 × 32 的动态指令增加约 4%，普通同步耗时由 8.782 变为 8.738 µs。

新增 72 组参数化用例，同时验证两种 Scale 入口，遍历九种输入输出 dtype 配对、四种输入输出独立对齐组合及两个 chunk 大小。用守卫值检查输出边界，用零容差检查有限数、NaN、Inf 和溢出标志。两份完整 UT 共 2071 passed、824 skipped。原始报告位于 `build/multi-tensor-evidence/vector`。
