"""F41 checks: OPEN replica windows / normalisation / targets, and the common error definitions."""
from pathlib import Path

import pytest
import torch

THESIS = Path(__file__).resolve().parents[1] / "scripts/experiments/thesis"


@pytest.fixture
def f41(monkeypatch):
    monkeypatch.syspath_prepend(str(THESIS))
    monkeypatch.syspath_prepend(str(THESIS / "exps"))
    import f41_open_epn
    return f41_open_epn


def _rec(tmp_path, T1=40, M=3, acc=0.5):
    """Constant-acceleration evader (x axis), pursuer at rest; one reset at t = 20 in env 0."""
    dt = 0.02
    t = torch.arange(T1).float()
    pe = torch.zeros(T1, M, 3)
    pe[..., 0] = (0.5 * acc * (t * dt) ** 2).unsqueeze(1)
    pe[..., 2] = 1.0
    ve = torch.zeros(T1, M, 3)
    ve[..., 0] = (acc * t * dt).unsqueeze(1)
    pp = torch.zeros(T1, M, 3)
    z = torch.cat([pe - pp, ve, torch.zeros_like(ve)], -1)
    done = torch.zeros(T1 - 1, M, dtype=torch.bool)
    done[19, 0] = True
    path = tmp_path / "rec.pt"
    torch.save({"z": z, "own_pos": pp, "done": done, "opponent": ["a/F27-x", "b", "c"], "step_dt": dt,
                "envs": torch.arange(M)}, path)
    return str(path)


def test_windows_pad_with_the_episode_start_and_time_resets(f41, tmp_path):
    D = f41.load(_rec(tmp_path), "cpu")
    assert D["tin"][20, 0] == 0 and D["tin"][20, 1] == 20 and D["start"][25, 0] == 20
    w = f41.window(D, torch.tensor([22, 5]), torch.tensor([0, 1]))
    assert w.shape == (2, 10, 10)
    assert torch.equal(w[0, :7], D["frames"][20, 0].expand(7, -1))          # padded with frame 20 (episode start)
    assert torch.equal(w[0, 7:], D["frames"][20:23, 0])
    assert torch.equal(w[1, :4], D["frames"][0, 1].expand(4, -1)) and torch.equal(w[1, -1], D["frames"][5, 1])


def test_normalisation_roundtrip_and_targets(f41, tmp_path):
    p = torch.tensor([[1.5, -2.0, 2.2], [0.0, 0.3, 0.0]])
    assert torch.allclose(f41.denorm_pos(f41.norm_pos(p)), p)
    assert torch.allclose(f41.norm_pos(p)[0], torch.tensor([0.75, -1.0, 1.0]))
    D = f41.load(_rec(tmp_path), "cpu")
    y = f41.targets(D, torch.tensor([3]), torch.tensor([1]), 5).view(5, 3)
    assert torch.allclose(f41.denorm_pos(y), D["pe"][4:9, 1], atol=1e-6)
    v = f41.valid_mask(D, 11)
    assert not v[9, 0] and v[20, 0] and not v[29, 1]                         # 9 + 11 crosses env 0's reset


def test_constant_acceleration_is_predicted_exactly(f41, tmp_path):
    D = f41.load(_rec(tmp_path), "cpu")
    dt, acc = D["step_dt"], 0.5
    dv_true = torch.zeros_like(D["ve"])
    dv_true[..., 0] = acc * f41.H * dt
    pos = lambda k: D["pe"] + D["ve"] * k * dt + 0.5 * (dv_true / (f41.H * dt)) * (k * dt) ** 2
    e, mask = f41.errors(D, pos, dv_true, dt)
    for k, v in e.items():
        assert v[mask].abs().max() < 1e-5, k
    # EPN-style velocity change from predicted positions at t + H -/+ 1 (central difference) is exact for constant acc.
    T1 = D["pe"].shape[0]
    t = 5
    pp = torch.stack([D["pe"][t + k] for k in range(1, 12)], 1)              # [M, 11, 3]
    dv = (pp[:, f41.H] - pp[:, f41.H - 2]) / (2 * dt) - D["ve"][t]
    assert torch.allclose(dv, dv_true[t], atol=1e-5)
