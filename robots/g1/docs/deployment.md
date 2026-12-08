# G1 板载部署

部署包放在 `artifacts/g1_320000/`。其中 `policy.onnx` 计算 29 个关节动作，`deploy_config.json` 记录关节顺序、默认姿态、增益、比例与限值。固定首帧片段用于接地待机，完整参考包含双臂展开、停留和复位。[文件校验](../artifacts/g1_320000/manifest.json)

## 离线验收

准备匹配的 Python 环境和固定版本的 NJU 源码。适配器会校验模型、参考和上游关键文件。两条命令分别检查完整片段和静态首帧，输出 29 维本地推理结果。

```bash
mkdir -p .deps
git -c core.autocrlf=false clone https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real.git .deps/nju
git -C .deps/nju checkout --detach f8f60d7bbdba68468c050ef100af02d752ca238e
python -m pip install -r deployment/requirements.txt
python deployment/run_g1.py --nju-root .deps/nju --prepare-only --align-heading
python deployment/run_g1.py --nju-root .deps/nju --prepare-only --align-heading --frame0-idle
```

## 真机阶段

在 PC2 按 NJU 指南编译并配置 C++ DDS 桥接，使用适配器为实机明确指定网卡和域。开始前完成 `ro_bridge_check.py`、控制权检查、遥控阻尼验证和现场吊架准备。确认 G1 的 `mode_machine=5` 与部署包的 29 关节合同匹配。[NJU 真机操作流程](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7bbdba68468c050ef100af02d752ca238e/docs/DEPLOY_G1.md#on-robot-procedure)

| 阶段 | 参数 | 验收操作 |
| --- | --- | --- |
| 悬吊 | `--stage air --no-policy` | 吊架承重，核对 `L2+B` 阻尼与 `L2+↑` 首帧过渡。 |
| 双脚接地 | `--stage feet --frame0-idle --align-heading` | 先过渡到首帧。双脚平放且主要承重、吊绳绷紧时用 `R1+A` 进入同模型的固定首帧待机。 |
| 完整片段 | `--stage slack --align-heading` | 接地待机验收通过后，按现场支撑条件和 NJU 状态提示执行 `R1+X`。 |

各阶段使用 `--require-check-mode`。通过 SSH 启动 PC2 时按 NJU 文档配置 `--allow-ssh`。完成动作或中止时让吊架承重，核对阻尼和控制程序退出。

`--align-heading` 在策略接管时对齐参考偏航。现场约 −26° 的偏航在仿真中曾触发未对齐策略的右膝速度保护。采用朝向对齐后，按归档姿态通过了仿真复跑。板载真实控制记录覆盖悬吊、失联阻尼与接地待机。右踝温升是继续验收完整动作的现场检查项。[验收数据](../results/hardware/validation.json)
