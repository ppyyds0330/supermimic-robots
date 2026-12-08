# 宇树 G1

在宇树 G1 29 自由度平台上复现 SuperMimic 论文配方，训练全身动作跟踪策略，并通过 NJU 的板载桥接流程验证自训策略。项目提供训练补丁、最终 ONNX、双臂展开参考、覆盖率评测和真机验收数据。

## 文件结构

```text
robots/g1/
├── training/            数据下载、过滤打包、论文训练配方和监控
├── evaluation/          全库评测、动作生成、CPU 回放和 NJU Sim2Sim
├── deployment/          G1 板载适配器和 ONNX 动作导出
├── artifacts/g1_320000/ 最终策略、关节配置、双臂参考和校验清单
├── results/             训练曲线、汇总评测、视频和真机验收
├── docs/                训练复现和板载运行步骤
├── licenses/            补丁所引用的上游许可
└── local_artifacts/      本地权重、原始评测数据和真机日志
```

## 项目结果

| 项目 | 归档结果 |
| --- | --- |
| 训练 | RTX 6000D，4,096 个环境，320,000 次向量迭代，约 15 小时 33 分 |
| BONES-SEED G1 训练库 | 129,491 条，50 Hz，263.03 小时 |
| BONES-SEED G1 全库完整跟踪 | 129,436 / 129,491，99.96% |
| LAFAN1 G1 跨库完整跟踪 | 25 / 40，62.5% |
| 双臂展开闭环仿真 | 326 帧，双脚全程接触，双腕横向距离增加约 0.50 m |
| G1 真机 | 完成悬吊首帧与阻尼接管，自训策略接管接地待机 29.22 秒 |

覆盖率评测从参考首帧启动，以 50 Hz 控制且关闭观测噪声。[覆盖率数据](results/evaluation/coverage.json) · [训练曲线](results/training/learning_curves.png) · [双臂展开仿真视频](results/evaluation/arm_opening_simulation.mp4)

归档的接地待机在右踝第二路温度读数达 81°C 后进入阻尼。该次日志覆盖首帧待机，完整双臂轨迹的证据见闭环仿真。[真机验收记录](results/hardware/validation.json) · [双臂仿真报告](results/evaluation/arm_opening_report.json)

## 从哪里开始

- 训练和评测按 [复现指南](docs/reproduction.md) 设置入口。最终运行参数见 [训练配置](training/paper_config.json)。
- 板载接口为 `obs[1,1570]`、`time_step[1,1]` 与 `actions[1,29]`。项目内 ONNX 提取了动作计算子图。模型与参考校验值见 [部署包清单](artifacts/g1_320000/manifest.json)。
- 在 G1 上安装 C++ DDS 桥接与验证策略接管，按照 [部署指南](docs/deployment.md) 逐阶段执行。

`local_artifacts/` 保存最终三组 PyTorch 检查点、含参考数据的原始 ONNX、仿真资产、逐条评测和真机原始日志。该目录由 Git 忽略。上游代码的固定版本和许可见 [第三方说明](THIRD_PARTY_NOTICES.md)。

Training data includes Motion Data by [Bones Studio](https://bones.studio/).

Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
