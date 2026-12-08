# 第三方来源与许可

两个机器人都基于 SuperMimic `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` 和 mjlab_research `379c55e88b1dec73f93943e524a879b2ebbf45c5`。两套上游实现均采用 Apache 2.0，原许可证随补丁记录保存。[SuperMimic 许可](robots/g1/licenses/SuperMimic-Apache-2.0.txt) · [mjlab_research 许可](robots/g1/licenses/mjlab-research-Apache-2.0.txt)

- X2 Ultra 机器人模型取自 `575cc6b988f976c23550e0db85aa1e5475d3652d`，保留原 MulanPSL-2.0 许可。重定向使用 NVIDIA SOMA Retargeter `cbdb2b494a2af82137bf9b6f15122d60167281c4`。[X2 模型许可](robots/x2/assets/x2_ultra/LICENSE) · [重定向来源](robots/x2/provenance/retarget/README_zh.md)
- G1 的 Sim2Sim、板载桥接和数据处理依赖 NJU、Unitree 与公开复现项目。[G1 固定版本和许可](robots/g1/THIRD_PARTY_NOTICES.md)
- 两个机器人按各自配方获取和处理 BONES-SEED。相关许可与访问要求见 [BONES-SEED 数据页](https://huggingface.co/datasets/bones-studio/seed)。

X2 的固定源码和补丁校验值记录在 `robots/x2/training/configs/`，可通过训练环境脚本还原到 Git 忽略的依赖目录。
