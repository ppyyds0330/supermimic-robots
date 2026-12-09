# SuperMimic Robots

**简体中文** · [English](README.en.md)

<table>
  <tr>
    <th align="center">灵犀 X2 Ultra · MuJoCo 仿真</th>
    <th align="center">灵犀 X2 Ultra · 真机行走</th>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/ppyyds0330/supermimic-robots/releases/download/v0.1.0/walk1_subject1_x2_full_261.3s.mp4">
        <img src="docs/media/x2-walk1-subject1-preview.gif" alt="灵犀 X2 跟踪 walk1_subject1 的仿真回放" width="440">
      </a>
      <br><sub>点击查看 4 分 21 秒完整回放 · 720p · 50 fps</sub>
    </td>
    <td align="center">
      <a href="https://github.com/ppyyds0330/supermimic-robots/releases/download/v0.1.0/x2-hardware-walk.mp4">
        <img src="docs/media/x2-hardware-walk-preview.gif" alt="灵犀 X2 在吊架保护下的真机行走" width="440">
      </a>
      <br><sub>点击查看 14 秒真机片段 · 吊架保护</sub>
    </td>
  </tr>
</table>

两段演示均来自 X2 的早期 NoPos 单动作实验。[完整原视频](https://github.com/ppyyds0330/supermimic-robots/releases/tag/v0.1.0)

本项目在**灵犀 X2 Ultra** 和**宇树 G1** 上复现 SuperMimic 全身动作跟踪。训练在可微世界模型中优化策略，再通过闭环仿真、ONNX 导出和分阶段硬件验收评估部署结果。[论文](https://arxiv.org/abs/2610.28480) · [官方实现](https://github.com/HybridRobotics/supermimic)

[![GitHub 星标](https://img.shields.io/github/stars/ppyyds0330/supermimic-robots?style=flat&logo=github)](https://github.com/ppyyds0330/supermimic-robots) [![MIT 许可](https://img.shields.io/github/license/ppyyds0330/supermimic-robots?style=flat)](LICENSE)

如果这份复现对你有帮助，欢迎给项目点个 Star。

## 主要结果

| 平台 | 训练库 | 向量迭代 | 训练库闭环到达末帧 | 入口 |
| --- | ---: | ---: | ---: | --- |
| 灵犀 X2 Ultra | 129,307 条 | 320,000 | 129,301 / 129,307（99.995%） | [X2 结果](robots/x2/results/paper_320000/report.md) |
| 宇树 G1 | 129,491 条 | 320,000 | 129,436 / 129,491（99.958%） | [G1 结果](robots/g1/results/evaluation/coverage.json) |

两项全库评测均从参考首帧开始，以 50 Hz 闭环跟踪。G1 另在 LAFAN1 G1 跨库评测中完成 25 / 40 条动作。[X2 评测记录](robots/x2/results/paper_320000/results.json) · [G1 评测记录](robots/g1/results/evaluation/coverage.json)

## 快速开始

克隆后从项目根目录运行完整性检查，使用 Python 3.13。

```bash
git clone https://github.com/ppyyds0330/supermimic-robots.git
cd supermimic-robots
python scripts/check_project.py
```

| 平台 | 数据与训练 | 回放与部署 |
| --- | --- | --- |
| X2 | 重定向、筛选和训练见 [X2 复现指南](robots/x2/docs/reproduction.md) | [CPU Sim2Sim](robots/x2/docs/reproduction.md#cpu-回放) |
| G1 | BONES-SEED G1 数据处理、训练和全库评测见 [G1 复现指南](robots/g1/docs/reproduction.md) | [板载部署](robots/g1/docs/deployment.md) · [双臂展开仿真](robots/g1/results/evaluation/arm_opening_simulation.mp4) |

`--full` 校验已有本地权重、归档、依赖与数组。X2 全量动作库按数据契约恢复，通过 `--require-data` 检查完整性。

## 部署验收

- **X2** 全量策略通过独立 CPU MuJoCo 与 ONNX 闭环回放，固定样例完成 564 帧。早期单动作的真机验收记录见归档说明。[X2 项目](robots/x2/README.md) · [单动作归档](robots/x2/docs/legacy_single_motion.md)
- **G1** 完成悬吊首帧过渡和阻尼验证。32 万步策略在接地时接管待机 29.22 秒，随后触发右踝温度保护。完整双臂动作的闭环结果来自仿真。[真机验收](robots/g1/results/hardware/validation.json) · [动作仿真报告](robots/g1/results/evaluation/arm_opening_report.json)

## 仓库结构

```text
supermimic-robots/
├── README.md                       中文项目首页
├── README.en.md                    英文项目说明
├── LICENSE                         项目原创代码和文档的 MIT 许可
├── THIRD_PARTY_NOTICES.md          来源版本记录
├── docs/
│   └── media/                      首页演示预览
├── scripts/
│   └── check_project.py            两个平台的完整性检查
├── robots/
│   ├── x2/
│   │   ├── training/               数据筛选、训练配方、X2 环境适配和上游补丁
│   │   ├── evaluation/             全库评测、固定样本评测和 CPU ONNX 回放
│   │   ├── artifacts/x2_320000/    32 万步模型清单和校验值
│   │   ├── assets/x2_ultra/        29 关节 MJCF、原始模型、网格和许可
│   │   ├── data/                   动作库契约、关节顺序、筛选结果和哈希
│   │   ├── provenance/retarget/    BONES-SEED 重定向脚本、固定配方和统计
│   │   ├── results/paper_320000/   训练曲线、全库覆盖率和回放记录
│   │   ├── docs/                   复现指南和早期单动作归档说明
│   │   └── local_artifacts/        本地保存的权重、日志和原始归档
│   └── g1/
│       ├── training/              数据准备、训练配方和上游补丁
│       ├── evaluation/            全库评测、参考动作制作和 Sim2Sim
│       ├── deployment/            板载运行、接口校验和 ONNX 导出
│       ├── artifacts/g1_320000/   策略 ONNX、关节配置和双臂展开参考
│       ├── results/               训练曲线、评测、仿真视频和真机验收
│       ├── docs/                  复现与部署指南
│       ├── licenses/              训练上游的许可证副本
│       ├── .deps/                 本地安装的 G1 上游依赖
│       └── local_artifacts/       本地保存的完整权重和验收归档
└── .deps/x2/                       本地安装的 X2 上游训练依赖
```

X2 与 G1 各自维护训练、评测、产物和结果目录。`.deps/` 和 `local_artifacts/` 由本地安装或归档恢复，训练数据按对应数据契约获取。X2 全量训练的中期检查点与回放保存在 `robots/x2/local_artifacts/archives/paper_320000/`，早期单动作工程的权重、部署记录和视频保存在 `robots/x2/local_artifacts/archives/legacy_single_motion/`。

## 致谢和来源

- 双平台训练基于 SuperMimic 和 mjlab_research，数据准备参考 CuboiLeo 的公开复现。[论文](https://arxiv.org/abs/2610.28480) · [SuperMimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) · [mjlab_research](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5) · [CuboiLeo 复现](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/ba6105349069bf040f1fdad60873d13138d505a2)
- X2 使用智元模型和 SOMA Retargeter，早期单动作参考 GMR。[X2 模型](https://github.com/AgibotTech/agibot_x2_urdf/tree/575cc6b988f976c23550e0db85aa1e5475d3652d/X2_URDF-v1.3.0) · [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter/tree/cbdb2b494a2af82137bf9b6f15122d60167281c4) · [GMR](https://github.com/YanjieZe/GMR)
- 动捕数据来自 BONES-SEED 和 LAFAN1。[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [LAFAN1 G1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74)
- G1 仿真与部署采用 NJU 桥接和 Unitree 模型，并参考其他公开实现。[NJU 复现与部署](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e) · [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d) · [supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy) · [loco-mujoco-real G1 部署](https://github.com/robfiras/loco-mujoco-real/blob/main/deployment/g1/README.md)
- 真机接口与 SDK 使用方式以厂商文档为准。[智元 AimDK X2](https://x2-aimdk.agibot.com/zh-cn/latest/) · [X2 仿真与强化学习](https://x2-aimdk.agibot.com/zh-cn/latest/sim_rl/index.html) · [Unitree SDK2](https://github.com/unitreerobotics/unitree_sdk2) · [SDK2 Python 低层接口](https://github.com/unitreerobotics/unitree_sdk2_python#low-level-status-and-control) · [G1 开发文档](https://support.unitree.com/home/en/G1_developer/quick_development)

Training data includes Motion Data by [Bones Studio](https://bones.studio/).

## 许可


项目维护者有权授权的原创代码和文档采用 [MIT License](LICENSE)。
第三方代码、机器人模型、SDK、动作数据、训练权重及演示视频
遵循各自适用的许可或授权条款。
