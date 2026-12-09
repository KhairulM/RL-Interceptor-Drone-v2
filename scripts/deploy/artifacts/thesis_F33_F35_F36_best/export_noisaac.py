"""Export the selected F33, F35 and F36 seed actors without Isaac Sim."""

import os
import shutil
import sys

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts/deploy/artifacts/thesis_F14_rls_s200"))
from export_noisaac import build, pec  # noqa: E402

CAMPAIGNS = (
    {
        "name": "F33_plain_s200",
        "campaign": "thesis-F33-v7-plain-s200",
        "obs_dim": 28,
        "adapter": None,
        "final_set_j": 0.621041,
    },
    {
        "name": "F35_est_fixed_s0",
        "campaign": "thesis-F35-v7-est-fixed-s0",
        "obs_dim": 31,
        "adapter": pec.OpponentAdapterConfig(
            kind="nf", target="dvel", z_mode="vel", history=10, horizon=10,
            forgetting=0.999, delta=0.01, p_max_ratio=1.0, freeze=True,
            reset_on_episode=True,
        ),
        "final_set_j": 0.632423,
    },
    {
        "name": "F36_est_rls_s200",
        "campaign": "thesis-F36-v7-est-rls-s200",
        "obs_dim": 31,
        "adapter": pec.OpponentAdapterConfig(
            kind="nf", target="dvel", z_mode="vel", history=10, horizon=10,
            forgetting=0.999, delta=0.01, p_max_ratio=1.0, freeze=False,
            reset_on_episode=True,
        ),
        "final_set_j": 0.692693,
    },
)
EXPORTS = (
    ("pursuer", "pursuer", "pursuer_stage24.pt"),
    ("evader", "evader", "evader_stage25.pt"),
    ("evader_stage23", "evader", "evader_stage23.pt"),
)
REFERENCE = os.path.join(REPO, "scripts/deploy/artifacts/thesis_F14_rls_s200")
BASIS = os.path.join(REPO, "experiments/thesis/F34_estimator_v7/models/nf_dvel_H10.pt")


def export(campaign_info, name, role, checkpoint):
    campaign_dir = os.path.join(REPO, "scripts/selfplay/outputs", campaign_info["campaign"])
    ckpt = os.path.join(campaign_dir, "checkpoints", checkpoint)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    is_estimator_pursuer = role == "pursuer" and campaign_info["adapter"] is not None
    obs_dim = campaign_info["obs_dim"] if role == "pursuer" else 28
    actor = build(ckpt, obs_dim)
    with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
        traced = torch.jit.trace(actor, torch.zeros(1, obs_dim), check_trace=False)
        probe = torch.randn(512, obs_dim)
        err = (actor(probe) - traced(probe)).abs().max().item()
    if err >= 1e-5:
        raise RuntimeError(f"Trace mismatch for {ckpt}: {err}")

    out = os.path.join(HERE, campaign_info["name"], name)
    if os.path.exists(out):
        raise FileExistsError(f"Refusing to overwrite existing export: {out}")
    os.makedirs(out)
    traced.save(os.path.join(out, pec.POLICY_TS_FILENAME))

    reference_role = "pursuer" if role == "pursuer" else "evader"
    meta = pec.load_metadata(
        os.path.join(REFERENCE, reference_role, pec.METADATA_FILENAME)
    )
    meta.artifact_version = pec.PE_ARTIFACT_VERSION
    meta.obs.obs_dim = obs_dim
    meta.obs.use_adapter = is_estimator_pursuer
    meta.adapter = campaign_info["adapter"] if is_estimator_pursuer else None
    meta.arena_z_max = 2.2
    meta.max_episode_length = 750
    meta.notes = {
        **meta.notes,
        "checkpoint": ckpt,
        "exported_by": "thesis_F33_F35_F36_best/export_noisaac.py",
        "task": "PursuitEvasion (thesis V7)",
        "trained_against": f"self-play pool of {campaign_info['campaign']}",
        "selection_metric": (
            f"F37 common final-evader-set mean neutralisation rate J="
            f"{campaign_info['final_set_j']:.6f} over 24 matchups"
        ),
    }

    if is_estimator_pursuer:
        shutil.copyfile(BASIS, os.path.join(out, pec.ADAPTER_BASIS_FILENAME))
        pec.load_opponent_adapter(out, campaign_info["adapter"])

    if meta.obs.expected_obs_dim() != obs_dim or meta.role != role:
        raise RuntimeError(f"Reference metadata has unexpected observation or role: {role}")
    meta_path = os.path.join(out, pec.METADATA_FILENAME)
    pec.save_metadata(meta, meta_path)
    if pec.load_metadata(meta_path).role != role:
        raise RuntimeError(f"Saved metadata has unexpected role: {role}")

    saved = torch.jit.load(os.path.join(out, pec.POLICY_TS_FILENAME))
    with torch.no_grad():
        saved_err = (actor(probe) - saved(probe)).abs().max().item()
    if saved_err >= 1e-5:
        raise RuntimeError(f"Saved actor mismatch for {ckpt}: {saved_err}")
    print(f"{ckpt} -> {out}: obs={obs_dim}, max error={saved_err:.3g}", flush=True)


if __name__ == "__main__":
    for campaign_info in CAMPAIGNS:
        for export_name, role, checkpoint in EXPORTS:
            export(campaign_info, export_name, role, checkpoint)
