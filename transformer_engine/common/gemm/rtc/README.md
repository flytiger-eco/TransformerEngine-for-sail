# PPU 890P CI coverage

Changes in this directory on a same-repository pull request targeting `v2.21`
select the RTC grouped GEMM gate and the MegaMoE replay. After the 890P wheel
build succeeds, the Qwen EP16 job also runs the fused MegaMoE comparison on
two nodes with eight PPUs each.
