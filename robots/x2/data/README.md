# X2 motion data

`packed/x2_bones_paper_50hz/` 是本轮训练使用的筛选后数据的规范位置：129,307 条、47,299,870 帧、50 Hz、262.777 小时。**当前只有元数据和两个完整小 NPY 文件，完整动作数组暂未补齐。**

六个 float32 数组：`root_pos_w(T,3)`、`root_quat_w(T,4)`、`root_lin_vel_w(T,3)`、`root_ang_vel_w(T,3)`、`joint_pos(T,29)`、`joint_vel(T,29)`。单位为 m/rad/s；四元数 WXYZ；速度为世界系。`motion_ends.npy` 是每条动作的排他结束帧，`motion_names.json` 和 `joint_names.json` 指定顺序。

`selected_source_indices.npy`、`filter_manifest.jsonl`、`manifest_summary.json` 保存原始条目映射和筛选结果。所有 NPY 的大小和 SHA-256 见 `DATA_ARRAY_SHA256.json`。

`fps.npy` 与 `selected_source_indices.npy` 已校验。`motion_ends.npy` 和六个完整数值数组需按清单重新获取或重建。用项目根目录的 `python scripts/check_project.py --full --require-data` 核对全库数据。获取状态见 `LOCAL_DATA_STATUS.json`。

轨迹、名称及原始标签不进入普通 Git，克隆代码不等于下载了数据。保留数据来源及其原始使用条件。
