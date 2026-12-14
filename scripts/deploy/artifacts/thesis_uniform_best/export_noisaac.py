"""Export the best uniform-sampled thesis pursuers and their stage-23 evaders."""

import os
import shutil
import sys

import torch
from omegaconf import OmegaConf
from torchrl.data import Composite, UnboundedContinuous
from torchrl.envs.utils import ExplorationType, set_exploration_type

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts/deploy"))
import pursuit_evasion_common as pec  # noqa: E402
from export_policy import extract_deterministic_actor  # noqa: E402
from omni_drones.learning.ppo.ppo import PPOConfig, PPOPolicy  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(REPO, "scripts/deploy/artifacts")
BASIS = os.path.join(REPO, "experiments/thesis/F34_estimator_v7/models/nf_dvel_H10.pt")
ACTION_DIM = 4

ADAPTER = pec.OpponentAdapterConfig(
    kind="nf",
    target="dvel",
    z_mode="vel",
    history=10,
    horizon=10,
    forgetting=0.999,
    delta=0.01,
    p_max_ratio=1.0,
    freeze=False,
    reset_on_episode=True,
)

CAMPAIGNS = (
    {
        "name": "estimator_rls_s100",
        "campaign": "thesis-D4-hedge-g10-s100",
        "reference": "thesis_F36_est_rls_s200",
        "obs_dim": 31,
        "adapter": ADAPTER,
        "final_set_j": 0.798924,
    },
    {
        "name": "estimator_fixed_s200",
        "campaign": "thesis-D5-uniform-est-fixed-s200",
        "reference": "thesis_F35_est_fixed_s0",
        "obs_dim": 31,
        "adapter": pec.OpponentAdapterConfig(
            kind="nf",
            target="dvel",
            z_mode="vel",
            history=10,
            horizon=10,
            forgetting=0.999,
            delta=0.01,
            p_max_ratio=1.0,
            freeze=True,
            reset_on_episode=True,
        ),
        "final_set_j": 0.734381,
    },
    {
        "name": "plain_s200",
        "campaign": "thesis-D5-uniform-plain-s200",
        "reference": "thesis_F33_plain_s200",
        "obs_dim": 28,
        "adapter": None,
        "final_set_j": 0.609826,
    },
)


def _spec(key, dim):
    return Composite(
        {"agents": Composite({key: UnboundedContinuous((1, 1, dim))}, shape=(1,))},
        shape=(1,),
    )


def _build(checkpoint, obs_dim):
    policy = PPOPolicy(
        OmegaConf.structured(PPOConfig),
        _spec("observation", obs_dim),
        _spec("action", ACTION_DIM),
        _spec("reward", 1),
        device="cpu",
    )
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    policy.eval()
    return extract_deterministic_actor(policy, "ppo")


def _export(campaign, folder, role, checkpoint_name, obs_dim):
    campaign_dir = os.path.join(
        REPO, "scripts/selfplay/outputs", campaign["campaign"]
    )
    checkpoint = os.path.join(campaign_dir, "checkpoints", checkpoint_name)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    output = os.path.join(HERE, campaign["name"], folder)
    if os.path.exists(output):
        raise FileExistsError(f"Refusing to overwrite existing export: {output}")

    actor = _build(checkpoint, obs_dim)
    with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
        traced = torch.jit.trace(actor, torch.zeros(1, obs_dim), check_trace=False)
        probe = torch.randn(512, obs_dim)
        trace_error = (actor(probe) - traced(probe)).abs().max().item()
    if trace_error >= 1e-5:
        raise RuntimeError(f"Trace mismatch for {checkpoint}: {trace_error}")

    os.makedirs(output)
    traced.save(os.path.join(output, pec.POLICY_TS_FILENAME))

    reference = os.path.join(ARTIFACTS, campaign["reference"], role)
    metadata = pec.load_metadata(
        os.path.join(reference, pec.METADATA_FILENAME)
    )
    metadata.artifact_version = pec.PE_ARTIFACT_VERSION
    metadata.obs.obs_dim = obs_dim
    metadata.obs.use_adapter = role == "pursuer" and campaign["adapter"] is not None
    metadata.adapter = campaign["adapter"] if metadata.obs.use_adapter else None
    metadata.notes = {
        **metadata.notes,
        "checkpoint": checkpoint,
        "exported_by": "thesis_uniform_best/export_noisaac.py",
        "task": "PursuitEvasion (thesis V7, uniform self-play)",
        "trained_against": f"self-play pool of {campaign['campaign']}",
    }
    if role == "pursuer":
        metadata.notes["selection_metric"] = (
            "F37 common final-evader-set mean neutralisation rate "
            f"J={campaign['final_set_j']:.6f}"
        )
    if metadata.obs.expected_obs_dim() != obs_dim or metadata.role != role:
        raise RuntimeError(f"Unexpected metadata for {role}: {metadata}")

    if metadata.obs.use_adapter:
        if not os.path.isfile(BASIS):
            raise FileNotFoundError(f"Estimator basis not found: {BASIS}")
        shutil.copyfile(BASIS, os.path.join(output, pec.ADAPTER_BASIS_FILENAME))
        pec.load_opponent_adapter(output, campaign["adapter"])

    metadata_path = os.path.join(output, pec.METADATA_FILENAME)
    pec.save_metadata(metadata, metadata_path)
    if pec.load_metadata(metadata_path).role != role:
        raise RuntimeError(f"Saved metadata has unexpected role: {role}")

    saved = torch.jit.load(os.path.join(output, pec.POLICY_TS_FILENAME))
    with torch.no_grad():
        saved_error = (actor(probe) - saved(probe)).abs().max().item()
    if saved_error >= 1e-5:
        raise RuntimeError(f"Saved actor mismatch for {checkpoint}: {saved_error}")
    print(
        f"{checkpoint} -> {output} (obs={obs_dim}, "
        f"trace error={saved_error:.1e})",
        flush=True,
    )


def main():
    for campaign in CAMPAIGNS:
        _export(campaign, "pursuer", "pursuer", "pursuer_stage24.pt", campaign["obs_dim"])
        _export(campaign, "evader_stage23", "evader", "evader_stage23.pt", 28)


if __name__ == "__main__":
    main()
