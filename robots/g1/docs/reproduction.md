# 训练与评测复现

## 上游环境

用 Linux、Python 3.13、支持训练锁定环境的 NVIDIA GPU，从项目根目录执行。正式训练使用 4,096 个并行环境，实测整卡显存峰值约 33 GiB。[完整运行记录](../results/training/final_run.json)

```bash
export G1_PROJECT="$(pwd)"
mkdir -p .deps
git -c core.autocrlf=false clone https://github.com/HybridRobotics/supermimic.git .deps/supermimic
git -C .deps/supermimic checkout --detach 5fb92297ab4fe3d86629d9f0c635334791bb0d5f
git -c core.autocrlf=false clone https://github.com/HybridRobotics/mjlab_research.git .deps/mjlab_research
git -C .deps/mjlab_research checkout --detach 379c55e88b1dec73f93943e524a879b2ebbf45c5
git -c core.autocrlf=false clone https://github.com/CuboiLeo/SuperMimic-Reproduced.git .deps/SuperMimic-Reproduced
git -C .deps/SuperMimic-Reproduced checkout --detach ba6105349069bf040f1fdad60873d13138d505a2
git -C .deps/supermimic apply "$G1_PROJECT/training/patches/supermimic-paper-recipe.patch"
git -C .deps/mjlab_research apply "$G1_PROJECT/training/patches/mjlab-reset-bins.patch"
cd "$G1_PROJECT/.deps/supermimic"
uv sync --python 3.13 --locked
```

## 数据与训练

在 Hugging Face 申请并取得 BONES-SEED 授权访问后登录，再运行下载和预处理。脚本按指定 revision 校验原包，从 120 Hz CSV 重采样为 50 Hz，执行名称和运动可行性过滤，生成 mjlab 的 packed 动作库。

```bash
uvx --from huggingface_hub hf auth login
uv run --with huggingface_hub python "$G1_PROJECT/training/download_bones.py"
uv run python "$G1_PROJECT/training/prepare_bones.py"

export G1_PAPER_DATA_DIR="$G1_PROJECT/data/packed/bones-seed-g1-paper"
export G1_FULL_RUN="$G1_PROJECT/runs/paper_g1"
mkdir -p "$G1_FULL_RUN"
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=disabled

uv run python "$G1_PROJECT/training/train_paper.py" SuperMimic-GenCoord-G1 \
  --device cuda:0 --num-envs 4096 --motion-file "$G1_PAPER_DATA_DIR" \
  --runner.run-name paper_g1 --runner.max-iterations 320000 \
  --runner.actor-obs proprio --runner.history-length 10 --runner.buffer-size 1000 \
  --runner.wm.horizon 8 --runner.wm.batch-size 2048 --runner.wm.num-batches 10 \
  --runner.policy.horizon 32 --runner.policy.batch-size 4096 \
  --runner.policy.gamma 0.99 --runner.policy.lam 0.95 --runner.policy.beta2 0.95 \
  --runner.wm.lr 0.0002 --runner.policy.lr 0.0002 \
  --runner.sampling-mode return --runner.replay-ratio 16 \
  2>&1 | tee "$G1_FULL_RUN/train.log"
```

Adam 的初始学习率为 `2e-4`，25 万次迭代内按余弦降至 3% 后保持。采集动作叠加标准差 `0.1` 的高斯噪声，返回值采样每秒分桶。训练包装器核对配方、记录更新次数和检查权重有限性。输出包括 Actor、Critic 和世界模型检查点。[配方记录](../training/paper_config.json) · [冒烟对比](../results/training/smoke_comparison.json)

梯度监控先用稳定日志建立基线，再按需读取增量。它写入异常回执供运维检查。训练包装器会在抽检发现非有限更新时退出。

```bash
uv run python "$G1_PROJECT/training/monitor_gradients.py" "$G1_FULL_RUN" --arm
uv run python "$G1_PROJECT/training/monitor_gradients.py" "$G1_FULL_RUN"
uv run --with matplotlib python "$G1_PROJECT/training/plot_training.py" "$G1_FULL_RUN"
```

## 评测与导出

在上面的训练环境运行 GPU 评测。全库脚本用本地最终检查点和清单校验同一策略。跨库评测先从 [LAFAN1 G1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) 按 `training/data_sources.json` 的 revision 把 `g1/` 下载到 `data/lafan1_g1/`，再运行 `evaluation/prepare_lafan1.py`。

```bash
uv run python "$G1_PROJECT/evaluation/evaluate_coverage.py" bones \
  --report "$G1_PROJECT/runs/bones_coverage.json"
uv run python "$G1_PROJECT/evaluation/evaluate_coverage.py" lafan1 \
  --report "$G1_PROJECT/runs/lafan1_coverage.json"
uv run python "$G1_PROJECT/evaluation/evaluate_nominal.py" \
  --checkpoints "$G1_FULL_RUN/final" --output "$G1_PROJECT/runs/nominal"
```

名义评测导出的 `policy_motion.onnx` 内含该次参考数据。用 `deployment/export_actor_onnx.py` 提取动作子图，脚本会核对原导出与新导出的动作输出。此步骤使用 `onnx` 和 `onnxruntime`。

```bash
python deployment/export_actor_onnx.py runs/nominal/policy_motion.onnx runs/nominal/policy.onnx
```

CPU 验收可在项目根目录用独立环境执行。名义仿真资源可从完整的本地备份读取，也可由 `evaluate_nominal.py` 重建。对后者可向 `replay_onnx.py` 传入 `--source runs/nominal`。

```bash
python -m pip install -r evaluation/requirements.txt
python evaluation/replay_onnx.py
python evaluation/generate_arm_opening.py --no-video
python evaluation/replay_nju.py --vendor .deps
```

NJU Sim2Sim 使用 `.deps/nju` 和 `.deps/unitree` 两个源目录，版本见 [第三方说明](../THIRD_PARTY_NOTICES.md)。`--matrix` 运行摩擦、控制延迟、增益和负载组合评测。结果写入 `runs/`。
