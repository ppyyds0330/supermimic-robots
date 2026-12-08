# BONES-SEED → X2 Ultra（云端重定向）

本目录仅完成动作重定向和数据校验，没有启动强化学习训练。原有 X2 权重和本地工程不变。

数据源：bones-studio/seed，提交 2f59b2077b9da34dd4e43618e705c7cb962c9a66，使用 soma_uniform.tar.gz 人类 BVH，不使用 G1 关节角。原始许可、动作标签及数据包都保存在 data/raw/seed/。

引擎：NVIDIA/soma-retargeter，提交 cbdb2b494a2af82137bf9b6f15122d60167281c4；Newton 1.3.0 / Warp 1.16.0。沿用其 X2 IK、人体比例缩放、足部接触和后处理：IK 24 次，限位权重 10，平滑权重 5.5，初始化 10 帧，稳定 5 帧；后处理肢体迭代 20 次。源动作按 120Hz 求解，之后转换为 50Hz。

模型：此前真机验证使用的 X2 Ultra v1.3.0，提交 575cc6b988f976c23550e0db85aa1e5475d3652d，非 Ultra-N。官方源模型在 assets/X2_URDF-v1.3.0/，独立适配在 assets/robotics/x2_ultra_v13/。固定头部两关节、删除头部 IK 目标、按名称映射参考姿态，保留 29 个身体关节。源文件不改。32 组姿态与官方 MuJoCo 的 FK 差异小于 1 微米。

原包逐批流式解压，最多 512 条并行，按长度分组，并保留可恢复检查点。向量化读取复用原始 NVIDIA 转换 kernel，13 条对照误差为 0；批量记录和足部目标缓存也通过原始实现逐坐标对照。vendor 代码文件未修改。

最终数据：data/packed/x2_bones_all_50hz/。六个 float32 NPY：root_pos_w(T,3)、root_quat_w(T,4)、root_lin_vel_w(T,3)、root_ang_vel_w(T,3)、joint_pos(T,29)、joint_vel(T,29)。单位 m/rad/s，四元数 WXYZ，线/角速度在世界系。每条动作只减去起始 root 的 XY 平移，保留姿态和航向。fps.npy=50；motion_ends.npy 为排他结束索引；motion_names.json 和 joint_names.json 指定顺序。

motions.jsonl 保存来源、逐条 SHA256、帧区间和质量标记；motion_metadata.jsonl 连接原始类别和文字标签。所有重定向轨迹都保留，速度超限/穿地等标记不会自动删除轨迹。training_candidate_indices.npy 只是额外的保守运动学筛选索引，不等于论文完整的语义筛选或动力学跟踪成功率。样例 NPZ 和 MuJoCo 参考回放在 data/samples/，回放不是 RL 策略或真机验证。

配方：数据目录 recipe.json；日志：records/full_retarget.log；完整性：records/full_validation.json、records/dataset_sha256.json、DELIVERY_SHA256.json。

断点续跑（仅未完成时）：bash scripts/launch_full.sh。
单条导出：vendor/soma-retargeter/.venv/bin/python scripts/export_motion.py --index 0 --output data/samples/motion0.npz。

按用户要求：全部结果保存到云端数据盘并核验后关闭容器，不释放实例，不下载到本地。关机请求记录在 records/shutdown_requested.json。
