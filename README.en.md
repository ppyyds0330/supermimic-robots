# SuperMimic Robots

[简体中文](README.md) · **English**

<table>
  <tr>
    <th align="center">Lingxi X2 Ultra · MuJoCo Simulation</th>
    <th align="center">Lingxi X2 Ultra · Hardware Walking Demo</th>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/ppyyds0330/supermimic-robots/releases/download/v0.1.0/walk1_subject1_x2_full_261.3s.mp4">
        <img src="docs/media/x2-walk1-subject1-preview.gif" alt="Lingxi X2 tracking walk1_subject1 in MuJoCo" width="440">
      </a>
      <br><sub>Full 4 min 21 sec replay · 720p · 50 fps</sub>
    </td>
    <td align="center">
      <a href="https://github.com/ppyyds0330/supermimic-robots/releases/download/v0.1.0/x2-hardware-walk.mp4">
        <img src="docs/media/x2-hardware-walk-preview.gif" alt="Lingxi X2 walking under an overhead safety gantry" width="440">
      </a>
      <br><sub>14 sec hardware clip · Overhead safety gantry</sub>
    </td>
  </tr>
</table>

Both demos come from the early X2 NoPos single-motion experiment. [Full videos](https://github.com/ppyyds0330/supermimic-robots/releases/tag/v0.1.0)

This project reproduces SuperMimic whole-body motion tracking on the **AgiBot Lingxi X2 Ultra** and **Unitree G1**. We optimize policies through a differentiable world model, export them to ONNX, and evaluate them through closed-loop simulation and staged hardware tests. [Paper](https://arxiv.org/abs/2610.28480) · [Official implementation](https://github.com/HybridRobotics/supermimic)

[![GitHub stars](https://img.shields.io/github/stars/ppyyds0330/supermimic-robots?style=flat&logo=github)](https://github.com/ppyyds0330/supermimic-robots) [![MIT license](https://img.shields.io/github/license/ppyyds0330/supermimic-robots?style=flat)](LICENSE)

If this reproduction helps with your work, please consider starring the repository.

## Results

| Robot | Training clips | Vectorized iterations | Closed-loop completions on training clips | Results |
| --- | ---: | ---: | ---: | --- |
| Lingxi X2 Ultra | 129,307 | 320,000 | 129,301 / 129,307 (99.995%) | [X2 results](robots/x2/results/paper_320000/report.md) |
| Unitree G1 | 129,491 | 320,000 | 129,436 / 129,491 (99.958%) | [G1 results](robots/g1/results/evaluation/coverage.json) |

Both full-library evaluations start at the first frame of each reference motion and track it in closed loop at 50 Hz. G1 also tracked 25 of 40 LAFAN1 G1 clips to the final frame in a cross-dataset evaluation. [X2 evaluation](robots/x2/results/paper_320000/results.json) · [G1 evaluation](robots/g1/results/evaluation/coverage.json)

## Quick start

Clone the repository and run the integrity check from its root with Python 3.13.

```bash
git clone https://github.com/ppyyds0330/supermimic-robots.git
cd supermimic-robots
python scripts/check_project.py
```

| Robot | Data and training | Replay and deployment |
| --- | --- | --- |
| X2 | Retargeting, filtering, and training in the [X2 reproduction guide](robots/x2/docs/reproduction.md) | [CPU Sim2Sim](robots/x2/docs/reproduction.md#cpu-回放) |
| G1 | BONES-SEED G1 processing, training, and full-library evaluation in the [G1 reproduction guide](robots/g1/docs/reproduction.md) | [Onboard deployment](robots/g1/docs/deployment.md) · [Arm-opening simulation](robots/g1/results/evaluation/arm_opening_simulation.mp4) |

Use `--full` to verify local weights, archives, dependencies, and arrays. Restore the full X2 motion library according to its data contract and use `--require-data` to check completeness.

## Deployment validation

- **X2.** The full-library policy completed a fixed 564-frame clip in an independent closed-loop CPU MuJoCo replay using ONNX. The early single-motion hardware test is documented in the archive. [X2 project](robots/x2/README.md) · [Single-motion archive](robots/x2/docs/legacy_single_motion.md)
- **G1.** The suspended robot passed the transition to the first reference pose and the damping checks. With its feet on the ground, the policy trained for 320,000 iterations took control and held the idle pose for 29.22 seconds before the right-ankle temperature protection triggered. The simulation report documents the full arm-opening motion in closed loop. [Hardware validation](robots/g1/results/hardware/validation.json) · [Simulation report](robots/g1/results/evaluation/arm_opening_report.json)

## Repository structure

```text
supermimic-robots/
├── README.md                       Chinese project overview
├── README.en.md                    English project overview
├── LICENSE                         MIT license for original code and documentation
├── THIRD_PARTY_NOTICES.md          Upstream source revisions
├── docs/
│   └── media/                      Demo previews
├── scripts/
│   └── check_project.py            Integrity checks for both robots
├── robots/
│   ├── x2/
│   │   ├── training/               Data filters, training recipes, X2 environment, and patches
│   │   ├── evaluation/             Full-library evaluation, fixed clips, and CPU ONNX replay
│   │   ├── artifacts/x2_320000/    Model manifests and checksums at 320,000 iterations
│   │   ├── assets/x2_ultra/        29-joint MJCF, original model, meshes, and license
│   │   ├── data/                   Motion data contract, joint order, filter results, and hashes
│   │   ├── provenance/retarget/    BONES-SEED retargeting scripts, recipe, and statistics
│   │   ├── results/paper_320000/   Training curves, library coverage, and replay records
│   │   ├── docs/                   Reproduction guide and early single-motion archive notes
│   │   └── local_artifacts/        Local weights, logs, and original archives
│   └── g1/
│       ├── training/              Data preparation, training recipes, and upstream patches
│       ├── evaluation/            Full-library evaluation, motion generation, and Sim2Sim
│       ├── deployment/            Onboard runtime, interface checks, and ONNX export
│       ├── artifacts/g1_320000/   Policy ONNX, joint configuration, and arm-opening reference
│       ├── results/               Training curves, evaluation, simulation, and hardware records
│       ├── docs/                  Reproduction and deployment guides
│       ├── licenses/              Upstream training licenses
│       ├── .deps/                 Locally installed G1 upstream dependencies
│       └── local_artifacts/       Local checkpoints and validation archives
└── .deps/x2/                       Locally installed X2 training dependencies
```

X2 and G1 have separate training, evaluation, artifact, and results directories. Local dependency and artifact directories are populated by installation or by restoring the archives. Obtain training data according to the corresponding data contract. Intermediate checkpoints and replays for the full X2 run are kept in `robots/x2/local_artifacts/archives/paper_320000/`. Weights, deployment records, and videos for the early single-motion experiment are kept in `robots/x2/local_artifacts/archives/legacy_single_motion/`.

## Acknowledgments and sources

- Training for both robots builds on SuperMimic and mjlab_research. Data preparation follows the public reproduction by CuboiLeo. [Paper](https://arxiv.org/abs/2610.28480) · [SuperMimic](https://github.com/HybridRobotics/supermimic/tree/5fb92297ab4fe3d86629d9f0c635334791bb0d5f) · [mjlab_research](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5) · [CuboiLeo's reproduction](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/ba6105349069bf040f1fdad60873d13138d505a2)
- X2 uses AgiBot's robot model and SOMA Retargeter. GMR informed the early single-motion experiment. [X2 model](https://github.com/AgibotTech/agibot_x2_urdf/tree/575cc6b988f976c23550e0db85aa1e5475d3652d/X2_URDF-v1.3.0) · [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter/tree/cbdb2b494a2af82137bf9b6f15122d60167281c4) · [GMR](https://github.com/YanjieZe/GMR)
- Motion capture data comes from BONES-SEED and LAFAN1. [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) · [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [LAFAN1 retargeted for G1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74)
- G1 simulation and deployment use the NJU bridge and Unitree model, with other public deployment projects as references. [NJU reproduction and deployment](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e) · [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d) · [supermimic_deploy](https://github.com/KyrieYoung926/supermimic_deploy) · [loco-mujoco-real G1 deployment](https://github.com/robfiras/loco-mujoco-real/blob/main/deployment/g1/README.md)
- The hardware interfaces and SDK usage follow the manufacturers' documentation. [AgiBot AimDK X2](https://x2-aimdk.agibot.com/zh-cn/latest/) · [X2 simulation and reinforcement learning](https://x2-aimdk.agibot.com/zh-cn/latest/sim_rl/index.html) · [Unitree SDK2](https://github.com/unitreerobotics/unitree_sdk2) · [SDK2 Python low-level interfaces](https://github.com/unitreerobotics/unitree_sdk2_python#low-level-status-and-control) · [G1 developer documentation](https://support.unitree.com/home/en/G1_developer/quick_development)

Training data includes Motion Data by [Bones Studio](https://bones.studio/).

## License

Original code and documentation that the project maintainers are authorized to license are released under the [MIT License](LICENSE). Third-party code, robot models, SDKs, motion data, trained weights, and demo media follow their respective license or authorization terms.
