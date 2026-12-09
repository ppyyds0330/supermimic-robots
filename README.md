# SuperMimic Robots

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
| X2 | 下文说明动作重定向和筛选，训练命令见 [X2 复现指南](robots/x2/docs/reproduction.md) | [CPU Sim2Sim](robots/x2/docs/reproduction.md#cpu-回放) |
| G1 | BONES-SEED G1 数据处理、训练和全库评测见 [G1 复现指南](robots/g1/docs/reproduction.md) | [板载部署](robots/g1/docs/deployment.md) · [双臂展开仿真](robots/g1/results/evaluation/arm_opening_simulation.mp4) |

`--full` 校验已有本地权重、归档、依赖与数组。X2 全量动作库按数据契约恢复，通过 `--require-data` 检查完整性。

## X2 动作重定向

### BONES-SEED 全量训练库

1. **从人体 BVH 开始。** 使用 BONES-SEED 的 `soma_uniform.tar.gz`，按批读取其中的 SOMA 人体骨架动作，保留原始动作标识、标签和哈希。每条人体动作直接以 X2 Ultra 为目标求解。[数据源](https://huggingface.co/datasets/bones-studio/seed)
2. **适配 X2 Ultra v1.3.0。** 从智元官方 URDF 生成重定向用模型，将头部 yaw、pitch 固定在零位，并从 SOMA 配置移除头部 IK 目标和骨架偏移。保留双腿 12、腰部 3、双臂 14 共 29 个身体关节和原关节限位，按关节名重排参考姿态。用 32 组姿态与对应的官方 MuJoCo 模型对照，关键连杆的正向运动学位置误差小于 1 µm。[模型适配](robots/x2/provenance/retarget/scripts/configure_x2.py) · [FK 校验](robots/x2/provenance/retarget/scripts/validate_x2_fk.py)
3. **用 SOMA 批量求解。** 沿用 NVIDIA SOMA Retargeter 的人体比例缩放、关节限位和平滑约束，以及足部接触后处理。按源动作的 120 Hz 求解，IK 迭代数 24，关节限位权重 10，平滑权重 5.5，初始化 10 帧、稳定 5 帧，后处理肢体迭代 20 次。我们编写了批量读取和记录脚本，将相近长度的动作组批，每批最多 512 条，并记录进度以支持断点续跑。快速 BVH 读取在 13 条样例上与上游转换结果一致。[批处理入口](robots/x2/provenance/retarget/scripts/retarget_bones_x2.py) · [运行配方](robots/x2/provenance/retarget/recipe.json)
4. **重采样到 50 Hz。** 根部位置和关节角使用线性插值，根部旋转使用 SLERP，再由重采样后的轨迹计算速度。每条轨迹减去首帧根部 XY 平移，保留高度和航向。输出六个 `float32` 数组 `root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_ang_vel_w`、`joint_pos` 和 `joint_vel`。坐标系为 X 前、Y 左、Z 上，根部位置单位为 m，四元数为 WXYZ，根部线速度和角速度在世界系，关节角和角速度单位为 rad 和 rad/s。`motion_ends.npy` 记录每段动作的排他结束帧，`motion_names.json` 与 `joint_names.json` 分别记录动作和关节顺序。[数据转换](robots/x2/provenance/retarget/scripts/x2_data_contract.py) · [数组契约](robots/x2/data/README.md)

重定向共得到 **142,220 条运动学轨迹**、51,915,358 帧。逐条检查四元数、关节限位、关节速度和足底穿地情况，结果写入质量标记并保留全部轨迹。`training_candidate_indices.npy` 收录其中未触发标记的 **50,396 条**。[重定向统计](robots/x2/provenance/retarget/manifest_summary.json)

32 万步实验的训练库另行构建。我们按日期和动作文件名匹配公开 G1 复现留下的语义排除表，筛掉依赖障碍物或座椅等条件的动作，剩余 **129,647 条**。随后用 X2 的 MuJoCo 模型复查穿地、高处支撑和静止悬空，并以 0.45–0.85 m 作为 X2 的直立高度区间。去掉 340 条后，将 **129,307 条**打包为 `x2_bones_paper_50hz`，用于正式训练。[训练筛选脚本](robots/x2/training/filter_bones.py) · [各阶段统计](robots/x2/data/packed/x2_bones_paper_50hz/manifest_summary.json)

### 早期 `walk1_subject1` 演示

首页两段视频对应 LAFAN1 的早期 X2 NoPos 单动作实验。我们把人体 BVH 的 `(X, Y, Z)` 转为 X2 右手坐标系中的 `(Z, X, Y)`，按人机腿长比例缩放根部轨迹，再按 X2 各段长度构造四肢目标。用 MuJoCo 的雅可比矩阵逐帧做阻尼最小二乘 IK，每帧最多 24 次迭代，拟合四肢位置与躯干、脚掌朝向，并约束关节范围和速度。脚掌朝向取 BVH Toe 关节的全局旋转并施加局部 `Rx(-90°)`，再按足底碰撞几何对齐地面。将 7,840 帧、30 Hz 的动作重采样为 **13,066 帧、50 Hz** 的单动作参考。[GMR 的脚掌坐标参考](https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/ik_configs/bvh_lafan1_to_g1.json) · [单动作归档](robots/x2/docs/legacy_single_motion.md)

## 部署验收

- **X2** 全量策略通过独立 CPU MuJoCo 与 ONNX 闭环回放，固定样例完成 564 帧。早期单动作的真机验收记录见归档说明。[X2 项目](robots/x2/README.md) · [单动作归档](robots/x2/docs/legacy_single_motion.md)
- **G1** 完成悬吊首帧过渡和阻尼验证。32 万步策略在接地时接管待机 29.22 秒，随后触发右踝温度保护。完整双臂动作的闭环结果来自仿真。[真机验收](robots/g1/results/hardware/validation.json) · [动作仿真报告](robots/g1/results/evaluation/arm_opening_report.json)

## 仓库结构

```text
supermimic-robots/
├── README.md                       项目首页、复现入口、致谢和许可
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

### 训练、重定向和数据

| 来源 | 本项目用途 | 固定版本或样本 |
| --- | --- | --- |
| [SuperMimic 论文](https://arxiv.org/abs/2610.28480) · [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) | 双平台训练主线和论文配方 | `5fb92297ab4fe3d86629d9f0c635334791bb0d5f` |
| [HybridRobotics/mjlab_research](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5) | 仿真训练环境、按一秒分桶的动作采样 | `379c55e88b1dec73f93943e524a879b2ebbf45c5` |
| [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/ba6105349069bf040f1fdad60873d13138d505a2) | G1 数据转换和筛选模块，亦为 X2 早期训练和全量库筛选的参考 | `ba6105349069bf040f1fdad60873d13138d505a2` |
| [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf/tree/575cc6b988f976c23550e0db85aa1e5475d3652d/X2_URDF-v1.3.0) | X2 Ultra v1.3.0 的 URDF、MJCF 和网格 | `575cc6b988f976c23550e0db85aa1e5475d3652d` |
| [NVIDIA SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter/tree/cbdb2b494a2af82137bf9b6f15122d60167281c4) | BONES-SEED 人体动作的 X2 批量 IK，使用 Newton 1.3.0 和 Warp 1.16.0 | `cbdb2b494a2af82137bf9b6f15122d60167281c4` |
| [General Motion Retargeting](https://github.com/YanjieZe/GMR) · [LAFAN1 导入实现](https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/utils/lafan1.py) | 早期 X2 单动作的 BVH 导入和脚掌坐标参考 | 资料参考 |
| [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) | X2 使用 `soma_uniform.tar.gz`，G1 使用 `g1.tar.gz` | `2f59b2077b9da34dd4e43618e705c7cb962c9a66` |
| [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | X2 早期单动作的原始 `walk1_subject1.bvh` | `walk1_subject1` |
| [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74) | G1 的 40 条跨库评测参考动作 | `ce1572906efe6157840e8474d5a0d7aa87481e74` |

### Sim2Sim、真机部署和 SDK 文档

| 来源 | 本项目用途 |
| --- | --- |
| [NJU SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e) · [G1 部署教程](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7bbdba68468c050ef100af02d752ca238e/docs/DEPLOY_G1.md) | G1 的 Sim2Sim、板载 DDS 桥接与分阶段验收，固定提交 `f8f60d7bbdba68468c050ef100af02d752ca238e` |
| [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d) | G1 29 自由度仿真模型，固定提交 `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d` |
| [Unitree SDK2](https://github.com/unitreerobotics/unitree_sdk2) · [SDK2 G1 示例](https://github.com/unitreerobotics/unitree_sdk2/tree/main/example/g1) · [G1 开发者文档](https://support.unitree.com/home/en/G1_developer/quick_development) | G1 板载 C++ 通信与低层开发资料 |
| [Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python) · [低层状态与控制说明](https://github.com/unitreerobotics/unitree_sdk2_python#low-level-status-and-control) | G1 Python 侧状态读取和通信接口核对 |
| [智元 AimDK X2](https://x2-aimdk.agibot.com/zh-cn/latest/) · [SDK 获取](https://x2-aimdk.agibot.com/zh-cn/latest/get_sdk/index.html) · [快速开始](https://x2-aimdk.agibot.com/zh-cn/latest/quick_start/index.html) · [容器开发](https://x2-aimdk.agibot.com/zh-cn/latest/quick_start/container_dev.html) | X2 SDK 与扩展包、开发环境和组网 |
| [X2 关节控制](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/control_mod/joint_control.html) · [传感接口](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/hal/sensor.html) · [预设动作](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/control_mod/preset_motion.html) · [SLAM 接口](https://x2-aimdk.agibot.com/zh-cn/latest/Interface/perception/SLAM.html) | 关节分组、真机控制、IMU 与位姿反馈的接口核对 |
| [X2 MuJoCo 运控仿真](https://x2-aimdk.agibot.com/zh-cn/latest/sim_contents.html) · [X2 仿真与强化学习](https://x2-aimdk.agibot.com/zh-cn/latest/sim_rl/index.html) · [X2 RL 部署](https://x2-aimdk.agibot.com/zh-cn/latest/rl_index.html) | 智元 MC、MuJoCo 仿真与策略部署文档 |
| [KyrieYoung926/supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy) | G1 部署方案调研和流程对照 |
| [robfiras/loco-mujoco-real](https://github.com/robfiras/loco-mujoco-real/blob/main/deployment/g1/README.md) | G1 实机部署配置和操作文档参考 |

| 运行环节 | 主要依赖 |
| --- | --- |
| 训练与物理仿真 | [PyTorch](https://pytorch.org/) · [MuJoCo](https://mujoco.org/) |
| 批量重定向与数值处理 | [Newton](https://github.com/newton-physics/newton) · [NVIDIA Warp](https://github.com/NVIDIA/warp) · [NumPy](https://numpy.org/) · [SciPy](https://scipy.org/) |
| 策略导出与推理 | [ONNX](https://onnx.ai/) · [ONNX Runtime](https://onnxruntime.ai/) |
| 通信与 X2 本地仿真 | [ROS 2](https://docs.ros.org/) · [Cyclone DDS](https://cyclonedds.io/) · [WSLg](https://github.com/microsoft/wslg) |

实验依赖版本见各平台的运行配置。[X2 训练](robots/x2/training/configs/runtime_packages.json) · [X2 回放](robots/x2/evaluation/requirements.txt) · [G1 回放](robots/g1/evaluation/requirements.txt) · [G1 部署](robots/g1/deployment/requirements.txt)

Training data includes Motion Data by [Bones Studio](https://bones.studio/).

## 许可

### 为什么没有仓库级 MIT 许可

本项目暂未为原创代码和文档声明统一的开源许可证。仓库包含不同来源的训练补丁、机器人资产和实验产物，第三方内容各自沿用原有授权。若将来选用 MIT，可明确授权项目维护者有权许可的原创代码和文档，并保留第三方的许可和声明。公开仓库的查看与站内 fork 按 GitHub 平台条款执行。[GitHub 仓库许可说明](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

- **训练和重定向上游。** SuperMimic、mjlab_research、SOMA Retargeter 采用 Apache-2.0。仓库保留训练上游的许可证与补丁，SOMA 的 X2 模型适配由本项目脚本生成。[SuperMimic 许可证](robots/g1/licenses/SuperMimic-Apache-2.0.txt) · [mjlab_research 许可证](robots/g1/licenses/mjlab-research-Apache-2.0.txt) · [SOMA Retargeter 许可证](https://github.com/NVIDIA/soma-retargeter/blob/cbdb2b494a2af82137bf9b6f15122d60167281c4/LICENSE)
- **复现与部署上游。** 运行时引用的 CuboiLeo 复现和 NJU 部署项目各自采用 MIT。Unitree MuJoCo、SDK2 和 SDK2 Python 的源码按 BSD-3-Clause 发布。[CuboiLeo 许可证](https://github.com/CuboiLeo/SuperMimic-Reproduced/blob/ba6105349069bf040f1fdad60873d13138d505a2/LICENSE) · [NJU 许可证](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7bbdba68468c050ef100af02d752ca238e/LICENSE) · [Unitree MuJoCo 许可证](https://github.com/unitreerobotics/unitree_mujoco/blob/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/LICENSE) · [SDK2 许可证](https://github.com/unitreerobotics/unitree_sdk2/blob/main/LICENSE) · [SDK2 Python 许可证](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/LICENSE)
- **X2 资产与 SDK。** X2 Ultra 模型、网格及其适配保留木兰宽松许可证第 2 版。AimDK 软件包通过智元渠道取得，适用对应发行包的条款。[X2 模型许可证](robots/x2/assets/x2_ultra/LICENSE) · [AimDK 获取说明](https://x2-aimdk.agibot.com/zh-cn/latest/get_sdk/index.html)
- **动作数据。** BONES-SEED 的使用、衍生结果和署名按 BONES Motion Capture Dataset License Agreement 执行。Ubisoft 原始 LAFAN1 使用 CC BY-NC-ND 4.0，G1 重定向版本见其数据页。原始数据按对应来源及其条款获取。[BONES 许可协议](https://huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md) · [LAFAN1 许可证](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt) · [LAFAN1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
