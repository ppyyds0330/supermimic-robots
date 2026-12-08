# 第三方来源与许可

| 来源 | 固定版本 | 本项目用途 |
| --- | --- | --- |
| [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` | 训练实现和论文配方补丁。Apache 2.0，见 [许可](licenses/SuperMimic-Apache-2.0.txt)。 |
| [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5) | `379c55e88b1dec73f93943e524a879b2ebbf45c5` | G1 仿真和一秒动作采样分桶补丁。Apache 2.0，见 [许可](licenses/mjlab-research-Apache-2.0.txt)。 |
| [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/ba6105349069bf040f1fdad60873d13138d505a2) | `ba6105349069bf040f1fdad60873d13138d505a2` | 运行时引用数据转换和过滤模块。MIT。 |
| [NJU SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e) | `f8f60d7bbdba68468c050ef100af02d752ca238e` | Sim2Sim、DDS 桥接、真机操作流程。运行时按上游许可安装。 |
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d) | `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d` | 29 自由度仿真模型。运行时按上游许可安装。 |

两份训练补丁修改了 SuperMimic 的优化器、训练与采集逻辑，以及 mjlab 的重置分桶。上游检出放在 `.deps/`，与项目源码分开。G1 的板载通信依赖 [Unitree SDK2](https://github.com/unitreerobotics/unitree_sdk2) 和 [SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python)。

BONES-SEED G1 和 LAFAN1 G1 通过原始数据渠道获取。数据版本、归档 SHA-256 与下载入口见 [数据源配置](training/data_sources.json)。带数据输出的原 ONNX 和原始参考片段存放在 Git 忽略的本地目录。[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) · [LAFAN1 G1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
