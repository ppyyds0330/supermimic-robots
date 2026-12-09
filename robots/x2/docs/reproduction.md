# X2 训练与评测复现

正式运行使用 Python 3.13.9、Torch 2.15.0+cu132、MuJoCo 4.0.1、Warp 1.19.0 和 RTX 6000D。训练为 4096 环境、50 Hz 控制、世界模型 H8、策略 H32、Adam 2e-4、seed 0 和 32 万步预算。[训练配置](../training/paper_config.json) · [实际包版本](../training/configs/runtime_packages.json)

## 训练环境

下列命令从统一项目根目录执行。环境脚本把固定上游和 X2 配方补丁安装至 `.deps/x2/`，并逐文件校验。也可以通过 `SUPERMIMIC_PYTHON` 使用已准备好的 Python 3.13 环境。

```bash
bash robots/x2/training/setup_environment.sh
bash robots/x2/training/run_python.sh training/source_contract.py
bash robots/x2/training/run_python.sh training/check_contract.py
```

## X2 动作重定向

### BONES-SEED 全量训练库

1. **从人体 BVH 开始。** 使用 BONES-SEED 的 `soma_uniform.tar.gz`，按批读取其中的 SOMA 人体骨架动作，保留原始动作标识、标签和哈希。每条人体动作直接以 X2 Ultra 为目标求解。[数据源](https://huggingface.co/datasets/bones-studio/seed)
2. **适配 X2 Ultra v1.3.0。** 从智元官方 URDF 生成重定向用模型，将头部 yaw、pitch 固定在零位，并从 SOMA 配置移除头部 IK 目标和骨架偏移。保留双腿 12、腰部 3、双臂 14 共 29 个身体关节和原关节限位，按关节名重排参考姿态。用 32 组姿态与对应的官方 MuJoCo 模型对照，关键连杆的正向运动学位置误差小于 1 µm。[模型适配](../provenance/retarget/scripts/configure_x2.py) · [FK 校验](../provenance/retarget/scripts/validate_x2_fk.py)
3. **用 SOMA 批量求解。** 沿用 NVIDIA SOMA Retargeter 的人体比例缩放、关节限位和平滑约束，以及足部接触后处理。按源动作的 120 Hz 求解，IK 迭代数 24，关节限位权重 10，平滑权重 5.5，初始化 10 帧、稳定 5 帧，后处理肢体迭代 20 次。我们编写了批量读取和记录脚本，将相近长度的动作组批，每批最多 512 条，并记录进度以支持断点续跑。快速 BVH 读取在 13 条样例上与上游转换结果一致。[批处理入口](../provenance/retarget/scripts/retarget_bones_x2.py) · [运行配方](../provenance/retarget/recipe.json)
4. **重采样到 50 Hz。** 根部位置和关节角使用线性插值，根部旋转使用 SLERP，再由重采样后的轨迹计算速度。每条轨迹减去首帧根部 XY 平移，保留高度和航向。输出六个 `float32` 数组 `root_pos_w`、`root_quat_w`、`root_lin_vel_w`、`root_ang_vel_w`、`joint_pos` 和 `joint_vel`。坐标系为 X 前、Y 左、Z 上，根部位置单位为 m，四元数为 WXYZ，根部线速度和角速度在世界系，关节角和角速度单位为 rad 和 rad/s。`motion_ends.npy` 记录每段动作的排他结束帧，`motion_names.json` 与 `joint_names.json` 分别记录动作和关节顺序。[数据转换](../provenance/retarget/scripts/x2_data_contract.py) · [数组契约](../data/README.md)

重定向共得到 **142,220 条运动学轨迹**、51,915,358 帧。逐条检查四元数、关节限位、关节速度和足底穿地情况，结果写入质量标记并保留全部轨迹。`training_candidate_indices.npy` 收录其中未触发标记的 **50,396 条**。[重定向统计](../provenance/retarget/manifest_summary.json)

32 万步实验的训练库另行构建。我们按日期和动作文件名匹配公开 G1 复现留下的语义排除表，筛掉依赖障碍物或座椅等条件的动作，剩余 **129,647 条**。随后用 X2 的 MuJoCo 模型复查穿地、高处支撑和静止悬空，并以 0.45–0.85 m 作为 X2 的直立高度区间。去掉 340 条后，将 **129,307 条**打包为 `x2_bones_paper_50hz`，用于正式训练。[训练筛选脚本](../training/filter_bones.py) · [各阶段统计](../data/packed/x2_bones_paper_50hz/manifest_summary.json)

### 早期 `walk1_subject1` 演示

首页两段视频对应 LAFAN1 的早期 X2 NoPos 单动作实验。我们把人体 BVH 的 `(X, Y, Z)` 转为 X2 右手坐标系中的 `(Z, X, Y)`，按人机腿长比例缩放根部轨迹，再按 X2 各段长度构造四肢目标。用 MuJoCo 的雅可比矩阵逐帧做阻尼最小二乘 IK，每帧最多 24 次迭代，拟合四肢位置与躯干、脚掌朝向，并约束关节范围和速度。脚掌朝向取 BVH Toe 关节的全局旋转并施加局部 `Rx(-90°)`，再按足底碰撞几何对齐地面。将 7,840 帧、30 Hz 的动作重采样为 **13,066 帧、50 Hz** 的单动作参考。[GMR 的脚掌坐标参考](https://github.com/YanjieZe/GMR/blob/master/general_motion_retargeting/ik_configs/bvh_lafan1_to_g1.json) · [单动作归档](legacy_single_motion.md)

## 数据和训练

训练筛选从 `X2_RAW_DATA_DIR` 读取原始 X2 packed 数据，输出至 `data/packed/x2_bones_paper_50hz/`。筛选同时使用本地归档中的 `g1_filter_reference.csv`。完整数组的名称、大小和 SHA-256 见 [数据合同](../data/README.md)。

```bash
python scripts/check_project.py --full --require-data
bash robots/x2/training/run_python.sh training/train_paper.py \
  --mode smoke --num-envs 4096 --steps 501 --label smoke_recheck
bash robots/x2/training/run_python.sh training/train_paper.py \
  --mode train --num-envs 4096 --steps 320000 --label paper_reproduction
```

使用独立运行标签。完整 X2 数值数组需要从数据来源取得或重建。已保存的权重、标称场景和 CPU 回放样例可独立使用。[重定向步骤](../provenance/retarget/README_zh.md)

## CPU 回放

```bash
python -m pip install -r robots/x2/evaluation/requirements.txt
python robots/x2/evaluation/replay_onnx.py
```

回放读取本地正式运行的 MuJoCo 场景、参考和 ONNX。样例为 `walk_turn`，结果写入 `robots/x2/runs/cpu_replay/`。已保存的检查点、原始视频和轨迹位于 `local_artifacts/runs/paper_full_320k/`。
