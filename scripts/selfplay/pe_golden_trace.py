"""Golden trace of PursuitEvasion in Isaac: fixed seed, seeded random agent actions, every step's output saved.

Record with the same overrides in two checkouts, then compare (exact equality, NaN == NaN):
    python scripts/selfplay/pe_golden_trace.py task=PursuitEvasion opponent_spec_path=<pool.json> +trace_steps=600 \
        +trace_out=<a.pt> [task overrides ...]
    python scripts/selfplay/pe_golden_trace.py --compare <a.pt> <b.pt> [--ignore key1,key2]
Optional +trace_policy=<ckpt> drives the agent with that checkpoint (deterministic actions plus the seeded Gaussian
noise); +trace_action_scale (default 0.5) scales that noise; --ignore skips keys present only in a
(e.g. stats removed on purpose).
Uses run_stage.yaml and run_stage's env construction, so the env is built exactly as in training and evaluation.
"""

import sys

import torch

KEYS = [("agents", "observation"), ("agents", "state"), ("agents", "reward"), "done", "terminated", "truncated",
        "stats", "info"]


def compare(path_a, path_b, ignore=()) -> int:
    a, b = torch.load(path_a, weights_only=False), torch.load(path_b, weights_only=False)
    if a.batch_size != b.batch_size:
        print(f"different lengths / shapes: {a.batch_size} vs {b.batch_size}")
        return 1
    bad = 0
    for key in sorted(a.keys(True, True), key=str):
        if (key[-1] if isinstance(key, tuple) else key) in ignore:
            continue
        x, y = a[key], b.get(key, None)
        if y is None or x.shape != y.shape or x.dtype != y.dtype:
            print(f"{key}: missing or different shape / dtype")
            bad += 1
            continue
        diff = ~((x == y) | (torch.isnan(x) & torch.isnan(y)))
        if diff.any():
            step = int(diff.reshape(diff.shape[0], -1).any(-1).nonzero()[0])
            print(f"{key}: first difference at step {step}, max |d| {(x.float() - y.float()).abs().nan_to_num(1e9).max():.3g}")
            bad += 1
    print("IDENTICAL" if not bad else f"{bad} key(s) differ")
    return int(bad > 0)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--compare":
    sys.exit(compare(sys.argv[2], sys.argv[3], sys.argv[5].split(",") if sys.argv[4:5] == ["--ignore"] else ()))

import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from omni_drones import init_simulation_app  # noqa: E402
from omni_drones.learning import ALGOS  # noqa: E402,F401  (registers the algo ConfigStore nodes, e.g. ppo)


@hydra.main(version_base=None, config_path=".", config_name="run_stage")
def main(cfg):
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    from run_stage import _build_transformed_env, _load_opponent_spec, _load_state_dict, _make_policy
    _load_opponent_spec(cfg)
    app = init_simulation_app(cfg)
    from omni_drones.envs.isaac_env import IsaacEnv

    base_env = IsaacEnv.REGISTRY[cfg.task.name](cfg, headless=cfg.headless)
    env = _build_transformed_env(cfg, base_env)
    env.set_seed(int(cfg.seed))
    gen = torch.Generator(device=base_env.device).manual_seed(int(cfg.seed))
    shape = env.action_spec[("agents", "action")].shape
    policy = None
    if cfg.get("trace_policy", None):            # drive the agent with a checkpoint (deterministic), like evaluation
        from torchrl.envs.utils import ExplorationType, set_exploration_type
        policy = _make_policy(cfg, env, base_env)
        _load_state_dict(policy, cfg.trace_policy, base_env.device)
        policy.eval()
    td, trace = env.reset(), []
    for _ in range(int(cfg.trace_steps)):
        scale = float(cfg.get("trace_action_scale", 0.5))
        noise = scale * torch.randn(shape, generator=gen, device=base_env.device)
        if policy is not None:
            with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
                td = policy(td)
            noise = noise + td[("agents", "action")]
        td.set(("agents", "action"), noise)
        td, td_next = env.step_and_maybe_reset(td)
        trace.append(td["next"].select(*KEYS).cpu())
        td = td_next
    torch.save(torch.stack(trace), cfg.trace_out)
    print(f"saved {len(trace)} steps to {cfg.trace_out}")
    base_env.close()   # TransformedEnv.close passes raise_if_closed, which IsaacEnv.close does not take
    app.close()


if __name__ == "__main__":
    main()
