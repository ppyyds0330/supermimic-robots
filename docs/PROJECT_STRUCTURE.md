# 项目结构

```text
supermimic-robots/
├── README.md
├── THIRD_PARTY_NOTICES.md
├── docs/
├── scripts/check_project.py
├── robots/
│   ├── x2/
│   │   ├── training/      训练入口、配方、数据筛选和 X2 适配
│   │   ├── evaluation/    全库评测、固定样本评测和 CPU 回放
│   │   ├── artifacts/     32 万步模型和校验清单
│   │   ├── assets/        X2 Ultra MJCF、网格与许可
│   │   ├── data/          动作库契约和当前可用数组
│   │   ├── provenance/    BONES-SEED 重定向配方与代码
│   │   ├── results/       训练曲线和全量报告
│   │   ├── docs/          复现指南和旧单动作归档说明
│   │   └── local_artifacts/  最终训练产物、日志、原始归档及回执
│   └── g1/
│       ├── training/
│       ├── evaluation/
│       ├── deployment/    G1 板载运行和 ONNX 导出入口
│       ├── artifacts/     32 万步模型、关节配置和双臂参考
│       ├── results/       全库评测、仿真视频和真机验收
│       ├── docs/
│       └── local_artifacts/
└── .deps/x2/              X2 已校验的上游训练依赖
```

X2 和 G1 的 `training/`、`evaluation/`、`artifacts/` 与 `results/` 各自独立。分别使用 [X2 说明](../robots/x2/README.md) 和 [G1 说明](../robots/g1/README.md) 查找入口。

X2 的中期检查点和中期回放在原始全量归档中恢复。旧单动作工程的权重、部署脚本和视频保存为独立归档。[旧单动作归档说明](../robots/x2/docs/legacy_single_motion.md)
