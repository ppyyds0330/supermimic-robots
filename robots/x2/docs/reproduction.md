# X2 训练与评测复现

正式运行使用 Python 3.13.9、Torch 2.15.0+cu132、MuJoCo 4.0.1、Warp 1.19.0 和 RTX 6000D。训练为 4096 环境、50 Hz 控制、世界模型 H8、策略 H32、Adam 2e-4、seed 0 和 32 万步预算。[训练配置](../training/paper_config.json) · [实际包版本](../training/configs/runtime_packages.json)

## 训练环境

下列命令从统一项目根目录执行。环境脚本把固定上游和 X2 配方补丁安装至 `.deps/x2/`，并逐文件校验。也可以通过 `SUPERMIMIC_PYTHON` 使用已准备好的 Python 3.13 环境。

```bash
bash robots/x2/training/setup_environment.sh
bash robots/x2/training/run_python.sh training/source_contract.py
bash robots/x2/training/run_python.sh training/check_contract.py
```

## 数据和训练

原始动作从 BONES-SEED/SOMA 重定向到 X2。训练筛选从 `X2_RAW_DATA_DIR` 读取原始 X2 packed 数据，输出至 `data/packed/x2_bones_paper_50hz/`。筛选同时使用本地归档中的 `g1_filter_reference.csv`。完整数组的名称、大小和 SHA-256 见 [数据合同](../data/README.md)。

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
