from pathlib import Path
import json,subprocess,os,platform,importlib.metadata
import torch,mujoco,warp,supermimic,mjlab
p=Path(__file__).resolve().parents[1]
record=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,mujoco=mujoco.__version__,warp=warp.__version__,supermimic_import=supermimic.__file__,mjlab_import=mjlab.__file__,gpu_cli=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),cpu_cgroup=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),memory_cgroup_bytes=Path('/sys/fs/cgroup/memory.max').read_text().strip(),old_weights_loaded=False)
(p/'local_artifacts/records').mkdir(parents=True,exist_ok=True)
(p/'local_artifacts/records/runtime_current.json').write_text(json.dumps(record,indent=2))
packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
(p/'local_artifacts/records/runtime_packages_current.json').write_text(json.dumps(packages,indent=2,sort_keys=True))
print('HARDWARE_AND_RUNTIME_RECORDED',json.dumps(record))
