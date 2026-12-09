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

## 第三步：为短列表的 Scale 增加并行 block

在第二步二进制上扫描 chunk 大小，16 × 65,537 BF16→FP32 的普通同步时间在 chunk 为 65,536、8192、2048 时分别为 19.00、11.22、20.41 µs。2048 使列表超过单次 launch 的 320 个 block。16 × 1,048,577 在这三种设置下为 60.72、112.38、277.50 µs。固定缩小 chunk 会损害大张量。

对少于 64 个张量的 Scale 列表，按最长张量估算预算，目标取单批 block 上限的一半，即 160。先把预算均分给每个张量，再以 2048 个元素（512 个线程 × 4）为单位向上取整。仅在整个列表仍可一次 launch 时缩小 chunk。已填满张量槽的列表、调用方给出的小 chunk 和工作量过大的列表沿用原分块。模型只需知道最长张量，遇到超出预算的张量即可提前退出。

| BF16→FP32 | 上一步 → 本步 grid | 上一步 → 本步 ACU µs | 普通同步 µs |
|---|---:|---:|---:|
| 16 × 65,536 | 16 → 128 | 25.87 → 12.41 | 19.068 → 11.234 |
| 16 × 65,537 | 32 → 144 | 25.76 → 10.66 | 18.984 → 11.224 |
| 同上，偏移 1 | 32 → 144 | 36.52 → 13.27 | 26.318 → 12.052 |

对齐的 16 × 65,537，ACU 的 achieved occupancy 从 17.96% 上升到 76.91%。动态指令从 252,336 增至 391,328，更多 block 带来的并行度抵消了额外指令。此例的主机提交耗时从 1.546 增至 1.628 µs。16 × 1,048,577 仍为 272 个 block，三种 dtype 配对的同步时间变化均小于 0.3 µs。

边界 UT 增加默认 65,536 的 chunk，覆盖短列表重分块。两份完整 UT 共 2107 passed、824 skipped。完整报告在 `build/multi-tensor-evidence/tile`。用 `check_consumers.py` 从 Python 入口验证 1D、2D、3D 混合形状，基线及三个优化版本的 ScaleTensor 输出和标志、全局及逐张量 L2、量化 scale 与倒数、Adam/SGD 参数与张量状态的 SHA-256 逐项相同。

## 第四步：将短列表分块用于其他逐元素算子

第三步的五组混合形状为 `(3,)`、`(11,21)`、`(16,4096)`、`(1,65537)` 和 `(7,3,37)`。从 Python 入口抓取 ACU 时，普通 Adam、SGD 和 ComputeScaleAndScaleInv 都只有 6 个 block，主要工作落在两个长张量上。三者按元素独立计算，无需操作块间部分和。将已验证的分块策略移入公共 launcher，由 functor 显式选择启用，并使用各自列表深度的张量槽上限。带部分和输出的 L2、FP8 master Adam 等路径继续使用调用方分块。

| Python 入口与数据类型 | 第三步 → 第四步 ACU µs | 完整 Python 调用同步 µs |
|---|---:|---:|
| 计算量化 scale 和倒数，FP32 amax | 198.03 → 22.73 | 149.73 → 18.60 |
| FusedAdam，BF16 参数和梯度、FP32 moments | 104.02 → 14.21 | 62.76 → 34.93 |
| FusedSGD，FP32、momentum=0.9 | 101.03 → 13.22 | 63.65 → 21.34 |
| L2，全局和逐张量，BF16 | 69.32 → 71.34 | 49.56 → 49.49 |

前三项由 6 个 block 变为 36 个，仍然各一次 launch。L2 保持 6 个 block 和 55,582 条执行指令。Python 时间使用正式入口，在另一张同型号空闲卡上按“第三步、第四步、第四步、第三步”交错复测。表中列出各自第一轮的批中位数；ACU 时间仅涵盖被选中的 kernel，其 replay 与普通运行的测量条件不同。[逐版本 ACU 和两轮 Python 计时](results/consumers-zw-m890p.csv)

五个版本的五组输出指纹逐项一致，其中 Adam 与 SGD 经过四次更新。第四步通过两份完整 UT，共 2107 passed、824 skipped。保留零容差断言。性能数据覆盖一台 ZW-M890P，混合形状的加速比对应上述五个张量；大张量和稀疏短列表应分别解读。

### 复现与取证

从基线和每个优化提交分别构建核心库。实测在隔离的 Python 3.12 环境中使用以下构建配置，NCCL 头文件取自容器的 PCCL wrapper。测试运行于各版本各自的 `libtransformer_engine.so`。新工作树根目录中的核心库也已更新为最终版，并从该目录再次运行两份完整 UT。824 个跳过项中，576 项为原地跨 dtype，192 项为原套件主动跳过的 FP16/BF16 互转，56 项受 MXFP8 设备能力限制。

```bash
export NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=90 NVTE_WITH_NCCL_EP=0
export CPATH="/usr/local/pccl/nccl_wrapper/include:/usr/local/pccl/include:${CPATH:-}"
export LIBRARY_PATH="/usr/local/pccl/nccl_wrapper/lib:/usr/local/pccl/lib:${LIBRARY_PATH:-}"
export NVTE_BUILD_MAX_JOBS=24 MAX_JOBS=24
python setup.py build_ext --inplace
python -m pytest -q -rs tests/pytorch/test_multi_tensor.py tests/pytorch/test_fused_optimizer.py
PYTHONPATH=. python benchmarks/multi_tensor/check_consumers.py --timing
PYTHONPATH=. CUDA_LAUNCH_BLOCKING=1 acu --profile-from-start off --set full \
  -k 'regex:multi_tensor_apply_kernel' -c 5 -o consumers.acurep \
  python benchmarks/multi_tensor/check_consumers.py --profile
```

本次有效原始报告在新工作树的 `build/multi-tensor-evidence` 中。五个 Scale 阶段目录 `base/host/vector/tile/shared` 各含 6 份 ACU 报告；`consumers/` 含 5 份多算子报告，每份包含上表算子和 device-scale 入口共 5 个 kernel。共 35 份有效报告、55 次 kernel 采集。原始基线 UT 日志保留了修正参考实现之前的 101 个失败，均来自同一二次幂参考计算。
