"""Run the pinned official algorithm with the isolated X2 task adapter.

Additions are input/finite checks and local versioned checkpoints. The official
Runner.run, WM learner, BPTT/critic, reward, replay, optimizers and CUDA graphs
are invoked unchanged. This file never imports the old reproduction package.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import torch

import supermimic.runners.supermimic_runner as official_runner
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device

from x2_env import ROOT, TASK_ID, env_cfg, profile, register_task
from source_contract import SOURCE_ROOT, verify_source_tree


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def assert_finite_tree(value):
    if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
        if not torch.isfinite(value).all().item():
            raise FloatingPointError("Nonfinite checkpoint tensor")
    elif isinstance(value, dict):
        for child in value.values():
            assert_finite_tree(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            assert_finite_tree(child)


def build_cfg(recipe, steps, label):
    r = recipe["runner"]
    policy = {k: v for k, v in r["policy"].items() if k != "type"}
    wm = {k: v for k, v in r["wm"].items() if k != "supervised_transitions_in_8_state_window"}
    return SuperMimicRunnerCfg(
        run_name=label, wandb_project="supermimic-x2-official", representation="gencoord",
        actor_obs="proprio", history_length=10, buffer_size=r["buffer_size"],
        replay_ratio=r["replay_ratio"], sampling_mode="return", max_iterations=steps,
        dynamics_hidden_dims=tuple(r["dynamics_hidden_dims"]),
        actor_hidden_dims=tuple(r["actor_hidden_dims"]),
        critic_hidden_dims=tuple(r["critic_hidden_dims"]), latent_dim=r["latent_dim"],
        slot_mix=r["slot_mix"], latent_bc_weight=r["latent_bc_weight"],
        termination_softness=r["termination_softness"],
        policy=ActorCriticPolicyLearnerCfg(**policy), wm=WorldModelLearnerCfg(**wm),
        log_interval=100, save_interval=10000,
    )


class MonitoredRunner(SuperMimicRunner):
    def __init__(self, *args, output, mode, shutdown_after_backup=False, **kwargs):
        self.output = Path(output)
        self.mode = mode
        self.shutdown_after_backup = shutdown_after_backup
        self.collection_steps = 0
        self.wm_updates = 0
        self.policy_updates = 0
        self.started = time.monotonic()
        self.last_status = 0.0
        self.last_loop_start = None
        self.steady_loop_times = []
        super().__init__(*args, **kwargs)
        self.world_model_learner.update = self.guard_update(self.world_model_learner.update, "wm")
        self.policy_learner.update = self.guard_update(self.policy_learner.update, "policy")
        # The official callback only uploads/logs/prunes artifacts. Local archives
        # replace that I/O callback, never the training/update operations.
        official_runner.log_model_artifact = self.archive_checkpoint

    def guard_update(self, original, kind):
        def checked(*args, **kwargs):
            result = original(*args, **kwargs)
            keys = list(result)
            values = list(result.values())
            host = torch.stack(values).detach().float().cpu().tolist() if values else []
            if not np.isfinite(host).all():
                raise FloatingPointError(f"Nonfinite {kind} update metrics")
            if kind == "wm":
                self.wm_updates += 1
            else:
                self.policy_updates += 1
            row = dict(collection_steps=self.collection_steps, kind=kind,
                       update=self.wm_updates if kind == "wm" else self.policy_updates,
                       elapsed_seconds=time.monotonic() - self.started,
                       metrics=dict(zip(keys, host, strict=True)))
            with (self.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            return result
        return checked

    def _create_log_dir(self):
        self.output.mkdir(parents=True, exist_ok=False)
        write_json(self.output / "runner_cfg.json", asdict(self.cfg))
        write_json(self.output / "env_cfg.json", asdict(self.env.cfg))
        return self.output

    def status(self, state):
        elapsed = time.monotonic() - self.started
        steady = float(np.mean(self.steady_loop_times[-1000:])) if self.steady_loop_times else None
        return dict(status=state, mode=self.mode, collection_steps=self.collection_steps,
                    max_iterations=self.cfg.max_iterations, wm_updates=self.wm_updates,
                    policy_updates=self.policy_updates, elapsed_seconds=elapsed,
                    steady_iteration_seconds=steady,
                    estimated_remaining_loop_seconds=None if steady is None else steady * (self.cfg.max_iterations - self.collection_steps),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    training_quality_verified=False, real_deployment_ready=False,
                    shutdown_after_verified_backup_authorized=self.shutdown_after_backup)

    def step(self):
        now = time.monotonic()
        if self.last_loop_start is not None and self.collection_steps >= 50:
            self.steady_loop_times.append(now - self.last_loop_start)
        self.last_loop_start = now
        count = super().step()
        self.collection_steps += 1
        if time.monotonic() - self.last_status >= 30:
            write_json(self.output / "progress.json", self.status("running"))
            self.last_status = time.monotonic()
        return count

    def archive_checkpoint(self, files, **kwargs):
        del kwargs
        step = ((self.collection_steps - 1) // self.cfg.save_interval) * self.cfg.save_interval + 1
        folder = self.output / "checkpoints" / f"step_{step:07d}"
        folder.mkdir(parents=True, exist_ok=False)
        hashes = {}
        for path in files:
            target = folder / Path(path).name
            shutil.copy2(path, target)
            hashes[target.name] = digest(target)
        write_json(folder / "manifest.json", dict(collection_steps_at_save=step, sha256=hashes))

    def _cleanup(self):
        write_json(self.output/'iteration_timings.json', self.steady_loop_times)
        folder = self.output / "final"
        folder.mkdir(parents=True, exist_ok=False)
        bundles = {"world_model.pt": self._wm.bundle(),
                   "actor.pt": self.policy_learner.actor.state_dict(),
                   "critic.pt": self.policy_learner.critic.state_dict()}
        for name, bundle in bundles.items():
            assert_finite_tree(bundle)
            torch.save(bundle, folder / name)
        optimizer_state = dict(
            world_model=[o.state_dict() for o in self.world_model_learner.optimizers],
            actor=[o.state_dict() for o in self.policy_learner.actor_optimizers],
            critic=[o.state_dict() for o in self.policy_learner.critic_optimizers],
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
            numpy_rng=np.random.get_state(), python_rng=random.getstate(),
            collection_steps=self.collection_steps,
        )
        torch.save(optimizer_state, folder / "optimizers_rng.pt")
        from supermimic.runners.exporter import _SingleEncoderOnnx, _export_module
        wrapper = _SingleEncoderOnnx(self.policy_learner.actor, 'motion', [3,3,29,29,29])
        _export_module(wrapper, (torch.zeros(1,1570),), ['obs'], ['actions'], str(folder), 'actor_only.onnx')
        write_json(folder / "manifest.json", {
            p.name: digest(p) for p in folder.iterdir() if p.suffix in {".pt", ".onnx"}
        })
        write_json(self.output / "result.json", self.status("smoke_passed" if self.mode == "smoke" else "training_completed"))
        super()._cleanup()


def goal_invariance_preflight():
    from supermimic.representations import _assemble_goal
    from mjlab.utils.lab_api.math import quat_apply, quat_mul
    g = torch.Generator().manual_seed(792)
    content = torch.randn(8,580,generator=g)
    rp = torch.randn(8,3,generator=g)
    rq = torch.randn(8,4,generator=g);rq = rq / rq.norm(dim=-1,keepdim=True)
    tp = torch.randn(8,10,3,generator=g)
    tq = torch.randn(8,10,4,generator=g);tq = tq / tq.norm(dim=-1,keepdim=True)
    full, actor = _assemble_goal(content,rp,rq,tp,tq)
    _, translated = _assemble_goal(content,rp+37,rq,tp-19,tq)
    torch.testing.assert_close(actor,translated,rtol=0,atol=0)
    angle = torch.tensor(.7)
    yaw = torch.tensor([torch.cos(angle/2),0.,0.,torch.sin(angle/2)]).expand(8,4)
    ywin = yaw[:,None,:].expand(8,10,4)
    _, rotated = _assemble_goal(content,quat_apply(yaw,rp),quat_mul(yaw,rq),quat_apply(ywin,tp),quat_mul(ywin,tq))
    torch.testing.assert_close(actor,rotated,rtol=2e-5,atol=2e-6)
    _, changed = _assemble_goal(content,rp,quat_mul(yaw,rq),tp,tq)
    assert torch.equal(actor[:,:580],changed[:,:580])
    assert (actor[:,580:]-changed[:,580:]).abs().max().item()>.1
    return dict(position_invariance=True,common_yaw_invariance=True,relative_heading_retained=True)


def input_preflight(runner):
    checks = goal_invariance_preflight()
    assert runner.motion_cmd.frames_per_bin == 50
    assert runner.cfg.cosine_decay_iterations == 250000
    assert runner.cfg.collection_action_noise == .1
    assert torch.backends.cuda.matmul.fp32_precision == 'tf32'
    opts = runner.world_model_learner.optimizers + runner.policy_learner.actor_optimizers + runner.policy_learner.critic_optimizers
    assert all(type(o) is torch.optim.Adam for o in opts)
    manifest = json.loads((ROOT/'data/packed/x2_bones_paper_50hz/manifest_summary.json').read_text())
    assert runner.motion.time_step_total == manifest['total_frames']
    assert len(runner.motion.motion_names) == manifest['clips']
    wm = runner._wm
    assert (wm.representation.full_state_dim, wm.representation.rep_state_dim,
            wm.representation.prediction_dim, wm.num_goals, wm.num_actions,
            wm.sim_context.output_dim) == (71, 68, 35, 670, 29, 33)
    robot = runner.env.unwrapped.scene["robot"]
    meta = profile()
    assert list(robot.joint_names) == meta["joint_names"]
    assert runner.env.unwrapped.sim.mj_model.nu == 29
    assert abs(runner.env.unwrapped.sim.mj_model.opt.timestep - 0.005) < 1e-9
    runner._seed_sim_history()
    obs = runner.env.get_observations()
    states = obs["full_state"]
    aux = wm.representation.extract_aux_state(states)
    rep = wm.representation.represent(states)
    context = wm.sim_context.read(runner.env.unwrapped)
    motion_time = runner.motion_cmd.time_steps.clone()
    original = runner._build_sim_obs_td(rep, aux, obs["actor"], motion_time, context)
    translated = aux.clone()
    translated[:, :3] += translated.new_tensor([2., -3., 1.])
    shifted = runner._build_sim_obs_td(rep, translated, obs["actor"], motion_time, context)
    assert torch.equal(original["history"], shifted["history"])
    assert torch.equal(original["goal_motion"], shifted["goal_motion"])
    assert original["history"].shape[1:] == (10, 93)
    assert original["goal_motion"].shape[-1] == 640
    assert set(original.keys()) == {"history", "goal_motion"}
    runner.policy_learner.actor.eval()
    with torch.no_grad():
        output = runner.policy_learner.actor(original)
    assert output.shape[-1] == 29 and torch.isfinite(output).all().item()
    return dict(**checks, history=[10, 93], actor_goal=640, onnx_main_input=1570,
                world_model_goal=670, action=29, sim_context=33,
                actor_translation_invariant=True, old_weights_loaded=False,
                configured_physics_dt=0.005, control_dt=runner.env.unwrapped.step_dt,
                num_envs=runner.env.num_envs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["preflight", "smoke", "train"], required=True)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--steps", type=int)
    p.add_argument("--label", required=True)
    args = p.parse_args()
    if not args.label.replace("_", "").isalnum():
        raise ValueError("Invalid run label")
    recipe = json.loads((ROOT / "training" / "paper_config.json").read_text())
    import supermimic
    import mjlab
    assert Path(supermimic.__file__).resolve().is_relative_to(SOURCE_ROOT / "supermimic")
    assert Path(mjlab.__file__).resolve().is_relative_to(SOURCE_ROOT / "mjlab_research")
    for directory, expected in (("supermimic", recipe["sources"]["supermimic"]["commit"]),
                                 ("mjlab_research", recipe["sources"]["mjlab"]["commit"])):
        count = verify_source_tree(directory, expected)
        print(f"OFFICIAL_SOURCE_SNAPSHOT_VERIFIED {directory} {count} {expected}", flush=True)
    seed = recipe["runner"]["seed_requested"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)
    device = setup_device("cuda:0")
    register_task()
    steps = args.steps or (501 if args.mode == "smoke" else recipe["runner"]["max_iterations"])
    cfg = build_cfg(recipe, steps, args.label)
    environment = create_env(env_cfg(num_envs=args.num_envs, seed=seed), args.num_envs, device)
    output = ROOT / "local_artifacts" / "runs" / args.label
    if output.exists():
        raise FileExistsError(output)
    runner = MonitoredRunner(environment, cfg, TASK_ID, device=device, output=output, mode=args.mode,
                             shutdown_after_backup=recipe["execution"]["shutdown_after_training"])
    try:
        with torch.random.fork_rng(devices=[0]):
            preflight = input_preflight(runner)
        runner.policy_learner.actor.train()
        write_json(ROOT / "local_artifacts" / "records" / f"{args.label}_input_contract.json", preflight)
        print("X2_INPUT_PREFLIGHT " + json.dumps(preflight), flush=True)
        if args.mode == "preflight":
            environment.close()
            return
        runner.run()
    except BaseException:
        output.mkdir(parents=True, exist_ok=True)
        failure = dict(**runner.status("failed"), error=traceback.format_exc())
        try:
            torch.save(dict(
                world_model=runner._wm.bundle(), actor=runner.policy_learner.actor.state_dict(),
                critic=runner.policy_learner.critic.state_dict(),
                wm_inputs=runner.world_model_learner._captured_update._inputs,
                policy_starts=runner.policy_learner._captured_update._inputs,
            ), output / "first_failure.pt")
        except BaseException:
            failure["diagnostic_save_error"] = traceback.format_exc()
        write_json(output / "failure.json", failure)
        raise


if __name__ == "__main__":
    main()
