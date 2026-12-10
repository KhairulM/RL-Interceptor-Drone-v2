"""Export F25 seed 100's final pursuer and last two evaders without Isaac Sim."""

import os
import sys

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts/deploy/artifacts/thesis_F14_rls_s200"))
from export_noisaac import build, pec  # noqa: E402

CAMPAIGN = os.path.join(REPO, "scripts/selfplay/outputs/thesis-F25-roncero-z22-15s-s100")
REFERENCE = os.path.join(REPO, "scripts/deploy/artifacts/thesis_F8b_roncero_s0")   # same task family, plain obs
OBS = 28
EXPORTS = (
    ("pursuer", "pursuer", "pursuer_stage24.pt"),
    ("evader", "evader", "evader_stage25.pt"),
    ("evader_stage23", "evader", "evader_stage23.pt"),
)


def export(name, role, checkpoint):
    ckpt = os.path.join(CAMPAIGN, "checkpoints", checkpoint)
    out = os.path.join(HERE, name)
    if os.path.exists(out):
        raise FileExistsError(f"Refusing to overwrite existing export: {out}")
    actor = build(ckpt, OBS)
    with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
        traced = torch.jit.trace(actor, torch.zeros(1, OBS), check_trace=False)
        probe = torch.randn(512, OBS)
        err = (actor(probe) - traced(probe)).abs().max().item()
        if err >= 1e-5:
            raise RuntimeError(f"Trace mismatch for {ckpt}: {err}")

    meta = pec.load_metadata(os.path.join(REFERENCE, role, pec.METADATA_FILENAME))
    if meta.obs.obs_dim != OBS or meta.role != role:
        raise RuntimeError(f"Reference metadata has unexpected observation or role: {role}")
    meta.arena_z_max = 2.2
    meta.max_episode_length = 750
    meta.notes = {
        **meta.notes,
        "checkpoint": ckpt,
        "exported_by": "thesis_F25_roncero_s100/export_noisaac.py; metadata adapted from F8b",
        "task": "PursuitEvasion (reward_mode=roncero, z_max 2.2, 750 steps)",
        "trained_against": "Hedge self-play pool of thesis-F25-roncero-z22-15s-s100",
    }

    os.makedirs(out)
    traced.save(os.path.join(out, pec.POLICY_TS_FILENAME))
    pec.save_metadata(meta, os.path.join(out, pec.METADATA_FILENAME))
    saved = torch.jit.load(os.path.join(out, pec.POLICY_TS_FILENAME))
    with torch.no_grad():
        saved_err = (actor(probe) - saved(probe)).abs().max().item()
    if saved_err >= 1e-5:
        raise RuntimeError(f"Saved actor mismatch for {ckpt}: {saved_err}")
    print(f"{checkpoint} -> {out}: obs={OBS}, max error={saved_err:.3g}", flush=True)


if __name__ == "__main__":
    for item in EXPORTS:
        export(*item)
