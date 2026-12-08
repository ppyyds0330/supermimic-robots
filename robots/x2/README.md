# 灵犀 X2 Ultra

复现 SuperMimic 的 X2 全量动作跟踪训练。正式运行处理 129,307 条 BONES-SEED/SOMA 重定向动作，共 262.78 小时，完成 320,000 次向量迭代。模型使用 1,570 维观测和 29 维动作，保留相对姿态与航向特征。[训练配方](training/paper_config.json) · [全量报告](results/paper_320000/report.md)

| 产物 | 入口 |
| --- | --- |
| 训练和数据筛选 | `training/train_paper.py`、`training/filter_bones.py` |
| 全库及固定样本评测 | `evaluation/evaluate_coverage.py`、`evaluation/evaluate_nominal.py` |
| 独立 CPU 回放 | `evaluation/replay_onnx.py` |
| 最终动作模型 | `artifacts/x2_320000/policy.onnx` · [校验清单](artifacts/x2_320000/manifest.json) |
| 动作重定向 | [来源、脚本与参数](provenance/retarget/README_zh.md) |
| 旧单动作实验 | [归档说明](docs/legacy_single_motion.md) |

全量末帧完成率来自训练库标称仿真，129,301 / 129,307。全量权重的真机验收仍待实测。旧单动作的部署代码和真机录像保存在独立归档中。全量模型代码、环境和回放入口见 [复现指南](docs/reproduction.md)。
