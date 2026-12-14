"""Export the seed-300 uniform RLS pursuer and stage-23 evader without Isaac."""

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
CAMPAIGN = "thesis-D4-uniform-t09-est-rls-s300"
CHECKPOINTS = os.path.join(REPO, "scripts/selfplay/outputs", CAMPAIGN, "checkpoints")
REFERENCE = os.path.join(
    REPO, "scripts/deploy/artifacts/thesis_uniform_best/estimator_rls_s100"
)
BASIS = os.path.join(REPO, "experiments/thesis/F34_estimator_v7/models/nf_dvel_H10.pt")
CRAZYFLIE_CFG = os.path.join(REPO, "omni_drones/robots/assets/usd/crazyflie.yaml")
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


def _build(checkpoint, obs_dim):
    def spec(key, dim):
        return Composite(
            {"agents": Composite({key: UnboundedContinuous((1, 1, dim))}, shape=(1,))},
            shape=(1,),
        )

    policy = PPOPolicy(
        OmegaConf.structured(PPOConfig),
        spec("observation", obs_dim),
        spec("action", ACTION_DIM),
        spec("reward", 1),
        device="cpu",
    )
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    policy.eval()
    return extract_deterministic_actor(policy, "ppo")


def _export(folder, role, checkpoint_name, obs_dim, reference_folder):
    checkpoint = os.path.join(CHECKPOINTS, checkpoint_name)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    output = os.path.join(HERE, folder)
    if os.path.exists(output):
        raise FileExistsError(f"Refusing to overwrite existing export: {output}")

    actor = _build(checkpoint, obs_dim)
    with torch.no_grad(), set_exploration_type(ExplorationType.MODE):
        traced = torch.jit.trace(actor, torch.zeros(1, obs_dim), check_trace=False)
        probe = torch.randn(512, obs_dim)
        error = (actor(probe) - traced(probe)).abs().max().item()
    if error >= 1e-5:
        raise RuntimeError(f"Trace mismatch for {checkpoint}: {error}")

    os.makedirs(output)
    traced.save(os.path.join(output, pec.POLICY_TS_FILENAME))
    metadata = pec.load_metadata(
        os.path.join(REFERENCE, reference_folder, pec.METADATA_FILENAME)
    )
    metadata.artifact_version = pec.PE_ARTIFACT_VERSION
    metadata.obs.obs_dim = obs_dim
    metadata.obs.use_adapter = role == "pursuer"
    metadata.adapter = ADAPTER if role == "pursuer" else None
    metadata.ctbr.max_thrust_ratio = float(OmegaConf.load(CRAZYFLIE_CFG).max_thrust_ratio)
    metadata.notes = {
        **metadata.notes,
        "checkpoint": checkpoint,
        "exported_by": "thesis_D4_uniform_t09_s300/export_noisaac.py",
        "task": "PursuitEvasion (thesis V7, uniform self-play)",
        "trained_against": f"self-play pool of {CAMPAIGN}",
        "trained_max_thrust_ratio": metadata.ctbr.max_thrust_ratio,
    }

    if metadata.obs.expected_obs_dim() != obs_dim or metadata.role != role:
        raise RuntimeError(f"Unexpected metadata for {role}: {metadata}")
    if metadata.ctbr.max_thrust_ratio != 0.9:
        raise RuntimeError(
            f"Expected exported max_thrust_ratio=0.9, got {metadata.ctbr.max_thrust_ratio}"
        )

    if metadata.obs.use_adapter:
        if not os.path.isfile(BASIS):
            raise FileNotFoundError(f"Estimator basis not found: {BASIS}")
        shutil.copyfile(BASIS, os.path.join(output, pec.ADAPTER_BASIS_FILENAME))
        pec.load_opponent_adapter(output, ADAPTER)

    metadata_path = os.path.join(output, pec.METADATA_FILENAME)
    pec.save_metadata(metadata, metadata_path)
    saved_metadata = pec.load_metadata(metadata_path)
    if saved_metadata.role != role or saved_metadata.ctbr.max_thrust_ratio != 0.9:
        raise RuntimeError(f"Saved metadata validation failed for {role}")

    saved = torch.jit.load(os.path.join(output, pec.POLICY_TS_FILENAME))
    with torch.no_grad():
        saved_error = (actor(probe) - saved(probe)).abs().max().item()
    if saved_error >= 1e-5:
        raise RuntimeError(f"Saved actor mismatch for {checkpoint}: {saved_error}")
    print(
        f"{checkpoint} -> {output} (obs={obs_dim}, max thrust ratio=0.9, "
        f"trace error={saved_error:.1e})",
        flush=True,
    )


def main():
    if float(OmegaConf.load(CRAZYFLIE_CFG).max_thrust_ratio) != 0.9:
        raise RuntimeError(f"Expected max_thrust_ratio=0.9 in {CRAZYFLIE_CFG}")
    _export("pursuer", "pursuer", "pursuer_stage24.pt", 31, "pursuer")
    _export("evader_stage23", "evader", "evader_stage23.pt", 28, "evader_stage23")


if __name__ == "__main__":
    main()
