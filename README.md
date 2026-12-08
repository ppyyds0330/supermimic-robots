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
| X2 | BONES-SEED/SOMA 重定向、筛选和训练配方见 [X2 复现指南](robots/x2/docs/reproduction.md) | [CPU Sim2Sim](robots/x2/docs/reproduction.md#cpu-回放) |
| G1 | BONES-SEED G1 数据处理、训练和全库评测见 [G1 复现指南](robots/g1/docs/reproduction.md) | [板载部署](robots/g1/docs/deployment.md) · [双臂展开仿真](robots/g1/results/evaluation/arm_opening_simulation.mp4) |

`--full` 校验已有本地权重、归档、依赖与数组。X2 全量动作库按数据契约恢复，通过 `--require-data` 检查完整性。

## 部署验收

- **X2** 全量策略通过独立 CPU MuJoCo 与 ONNX 闭环回放，固定样例完成 564 帧。早期单动作的真机验收记录见归档说明。[X2 项目](robots/x2/README.md) · [单动作归档](robots/x2/docs/legacy_single_motion.md)
- **G1** 完成悬吊首帧过渡和阻尼验证。32 万步策略在接地时接管待机 29.22 秒，随后触发右踝温度保护。完整双臂动作的闭环结果来自仿真。[真机验收](robots/g1/results/hardware/validation.json) · [动作仿真报告](robots/g1/results/evaluation/arm_opening_report.json)

## 仓库结构

```text
robots/x2/   X2 训练、重定向、评测与模型契约
robots/g1/   G1 训练、评测、最终 ONNX 与板载部署
scripts/     两个平台的完整性检查
docs/        目录说明与演示预览
```

大体积训练数据、私有运行日志及原始归档按本地目录管理。[完整目录说明](docs/PROJECT_STRUCTURE.md)

## 来源与许可

训练基于官方 SuperMimic 与 mjlab_research，G1 部署参考 NJU 板载桥接，数据处理参考公开复现项目。[第三方来源和固定版本](THIRD_PARTY_NOTICES.md)

Training data includes Motion Data by [Bones Studio](https://bones.studio/).

Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
