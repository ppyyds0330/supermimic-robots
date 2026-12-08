# X2 Ultra / paper recipe / 2026-12-03

- [训练报告](report.md)、[结构化结果](results.json)、[数值摘要](metrics_summary.json)。
- [完整训练配方](../../training/paper_config.json)
- 数据：129,307 条动作、262.777 小时，X2 29 关节。
- 320,000 次向量迭代；WM 和策略各 127,997 次更新；耗时 59,931.42 秒。
- 全训练库标称完成率：129,301/129,307；6 条触发高度或倾斜终止。
- 独立 CPU MuJoCo + ONNX：行走转向 564/564 帧，完成。
- 此次没有新权重真机测试；不把旧策略的真机视频计入此次实验。

![Training metrics](training_metrics.png)

最终权重、完整轨迹和视频位于本地 `robots/x2/local_artifacts/runs/paper_full_320k/`。中期产物在[历史归档](../../docs/legacy_single_motion.md)。最终文件路径和哈希见[策略清单](../../artifacts/x2_320000/manifest.json)。
