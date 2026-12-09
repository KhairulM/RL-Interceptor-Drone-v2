"""F38 checks: lazy windows == estimator.windows, GRU adapter replay == GRU training features, gate logic."""
import torch
from pathlib import Path

import pytest

THESIS = Path(__file__).resolve().parents[1] / "scripts/experiments/thesis"


@pytest.fixture
def mods(monkeypatch):
    monkeypatch.syspath_prepend(str(THESIS))
    monkeypatch.syspath_prepend(str(THESIS / "exps"))
    import estimator
    import f38_gru_estimator as f38
    return estimator, f38


def _traj(T1=60, M=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(T1, M, 9, generator=g)
    done = torch.rand(T1 - 1, M, generator=g) < 0.05
    return z, done


def test_lazy_windows_match_estimator_windows(mods):
    est, f38 = mods
    z, done = _traj()
    mean, std = z.reshape(-1, 9).mean(0), z.reshape(-1, 9).std(0)
    X, Y, col = est.windows(z, done, 10, est.HISTORY, mean, std, "dvel")
    ep, Yl, valid = f38._targets(z, done, 10, "dvel")
    t, m = valid.nonzero(as_tuple=True)
    Xl = f38.lazy_windows((z - mean) / std, ep, t, m, est.HISTORY)
    assert torch.equal(m, col) and torch.allclose(Xl, X) and torch.allclose(Yl[t, m], Y)


def test_gru_adapter_replay_matches_training_features(mods, tmp_path):
    est, f38 = mods
    oa = est._adapt_module()
    torch.manual_seed(1)
    phi = oa.GRUBasis(8, 16)
    theta0 = torch.randn(3, 9)
    z, done = _traj()
    mean, std = z.reshape(-1, 9).mean(0), z.reshape(-1, 9).std(0)
    path = tmp_path / "gru.pt"
    torch.save({"kind": "gru", "phi": phi.state_dict(), "theta0": theta0, "z_mean": mean, "z_std": std, "d": 8,
                "hidden": 16, "horizon": 10, "history": 10, "target": "dvel"}, path)
    ep, _, _ = f38._targets(z, done, 10, "dvel")
    with torch.no_grad():
        f, _ = f38._gru_features(phi, (z - mean) / std, ep)
    want = f @ theta0.T
    ad = oa.OpponentAdapter(z.shape[1], kind="gru", horizon=10, model_path=str(path), target="dvel", freeze=True)
    for k in range(z.shape[0]):
        if k > 0 and bool(done[k - 1].any()):
            ad.reset(done[k - 1].nonzero().squeeze(-1))
        assert torch.allclose(ad.step(z[k]), want[k], atol=1e-5)
    # Chunked training (state carried across chunks) gives the same features as one pass.
    with torch.no_grad():
        fa, h = f38._gru_features(phi, ((z - mean) / std)[:25], ep[:25])
        h = torch.where((ep[25] != ep[24]).unsqueeze(-1), torch.zeros_like(h), h)
        fb, _ = f38._gru_features(phi, ((z - mean) / std)[25:], ep[25:], h)
    assert torch.allclose(torch.cat([fa, fb]), f, atol=1e-6)


def test_gru_training_runs_and_loads(mods, tmp_path, monkeypatch):
    est, f38 = mods
    monkeypatch.setattr(f38, "log_progress", lambda *a, **k: None)
    z, done = _traj(T1=80, M=10)
    path = tmp_path / "traj.pt"
    torch.save({"z": z, "done": done, "opponent": [f"o{i % 3}" for i in range(10)]}, path)
    m = f38.train_gru(str(path), 10, str(tmp_path / "g.pt"), d=4, hidden=8, epochs=1, chunk=30, env_batch=4)
    assert m["kind"] == "gru" and len(m["train_log"]) == 1
    mc = f38.train_gru(str(path), 10, str(tmp_path / "gc.pt"), d=4, hidden=8, epochs=1, chunk=30, env_batch=4,
                       max_samples=100)
    assert 100 <= mc["n_train"] < m["n_train"] and mc["n_train_envs"] < m["n_train_envs"]
    mf = f38.train_nf_full(str(path), 10, str(tmp_path / "n.pt"), d=4, hidden=8, epochs=1, batch=64)
    assert mf["n_train"] > 0
    err, valid, *_ = est.replay(str(path), 10, kind="gru", model_path=str(tmp_path / "g.pt"), target="dvel",
                                delta=0.01, forgetting=0.999)
    assert bool(valid.any()) and torch.isfinite(err[valid]).all()


def test_gate(mods):
    _, f38 = mods

    def s(mean, f27):
        return {"mean": mean, "by_opponent": {"a/F27-x": f27, "b/F33": 0.1}}

    res = {"test/NF_RLS": s(0.150, 0.193), "test/NF_full_RLS": s(0.140, 0.190),
           "test/GRU_fixed": s(0.139, 0.160), "test/GRU_RLS": s(0.125, 0.180)}
    cost = {"nf_fixed": 1.0, "nf_rls": 2.0, "gru_fixed": 1.5, "gru_rls": 30.0}
    g = f38.gate(res, cost, "GRU_fixed")       # 0.139 > 0.9 * 0.140, but F27 0.160 <= 0.9 * 0.190 and 0.139 <= 0.140
    assert g["reference"] == "NF_full_RLS" and g["accuracy_pass"] and g["pass"]
    g = f38.gate(res, cost, "GRU_RLS")         # accurate, but 2 x 28 ms / 117 ms slowdown
    assert g["accuracy_pass"] and not g["cost_pass"] and not g["pass"]
    res["test/GRU_fixed"] = s(0.141, 0.120)
    assert not f38.gate(res, cost, "GRU_fixed")["accuracy_pass"]
