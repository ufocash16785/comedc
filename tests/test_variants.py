"""Step 3 variants: dyn_coe_ucb, unipool_coe, dyn_coe_gated (structure checks + short CPU training runs)."""
import copy
import math

import pytest
import torch

from config import ModelConfig, GroupingConfig, TrainConfig
from model import CoMEv2, DynamicCircuitFFN
from train import train

SMALL = dict(vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256, max_seq_len=128,
             come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64, d_shared=32, unipool_n_cells=2048)
GSMALL = dict(regroup_every=10, phase_a_frac=0.7, stats_candidates=256, stats_tokens_per_circuit=32)


def grad_norms(model):
    return {k: float(torch.stack([p.grad.norm() for p in v if p.grad is not None]).norm())
            for k, v in model.param_groups().items() if any(p.grad is not None for p in v)}


# ---------------------------------------------------------------- full-size structure
def test_full_size_counts():
    out = {}
    for arm in ["dyn_coe", "dyn_coe_ucb", "unipool_coe", "dyn_coe_gated"]:
        mc = ModelConfig(arm=arm, come_layers=[4, 8]).apply_arm()
        m = CoMEv2(mc, GroupingConfig(), seed=0)
        pc = m.count_params()
        assert pc["active_cells_per_token_per_layer"] == 1024
        out[arm] = pc
        if arm == "unipool_coe":
            # pool counted once: 3 * 32768 * 768
            assert pc["cell_pool"] == 3 * 32768 * 768, pc["cell_pool"]
            a, b = m.come_modules()
            assert a.U is b.U and a.V is b.V and a.U is m.cell_pool.U
            assert a.M.shape == (32, 512) and a.N == 32768 and a.routers[0] is not b.routers[0]
            assert sum(1 for n, _ in m.named_parameters() if n.endswith(".U")) == 1
        if arm == "dyn_coe_gated":
            cm = m.come_modules()[0]
            assert cm.M.shape == (32, 768) and cm.m_active == 512
            counts = torch.bincount(cm.M.reshape(-1), minlength=cm.N)
            assert counts.min() >= 1 and counts.max() <= 2       # wrapped disjoint init, 24576 slots on 16384
        del m
    ref = out["dyn_coe"]["total"]
    assert abs(out["dyn_coe_ucb"]["total"] - ref) == 0
    assert abs(out["dyn_coe_gated"]["total"] - ref) / ref < 0.01


def test_full_size_fwd_bwd_finite():
    x = torch.randint(0, 50257, (1, 32), generator=torch.Generator().manual_seed(0))
    for arm in ["unipool_coe", "dyn_coe_gated"]:
        mc = ModelConfig(arm=arm, come_layers=[4, 8]).apply_arm()
        m = CoMEv2(mc, GroupingConfig(), seed=0)
        _, loss, lb = m(x, x)
        (loss + 0.01 * lb).backward()
        g = grad_norms(m)
        assert torch.isfinite(loss) and all(math.isfinite(v) and v > 0 for v in g.values()), (arm, g)
        del m


# ---------------------------------------------------------------- dyn_coe_gated
def test_gated_keeps_exactly_m_active_cells_per_token():
    mc = ModelConfig(arm="dyn_coe_gated", d_model=64, n_cells=512, n_circuits=8, circuit_size=32,
                     d_shared=16).apply_arm()
    f = DynamicCircuitFFN(mc, GroupingConfig())
    f.reset_parameters(torch.Generator().manual_seed(0))
    assert f.m == 48 and f.m_active == 32
    xs = torch.randn(10, 64)
    w = f._cell_gate(xs, f.cell_keys[f.M[0]])
    assert w.shape == (10, 48)
    assert ((w > 0).sum(-1) == 32).all() and torch.allclose(w.sum(-1), torch.full((10,), 32.0))


@pytest.mark.parametrize("dispatch", ["loop", "batched"])
def test_gated_dispatch_equivalence(dispatch):
    mc = ModelConfig(arm="dyn_coe_gated", d_model=64, n_cells=512, n_circuits=8, circuit_size=32, d_shared=16,
                     circuit_dispatch="batched", bmm_max_pad=1e9).apply_arm()
    a = DynamicCircuitFFN(mc, GroupingConfig(stats_candidates=0)); a.reset_parameters(torch.Generator().manual_seed(1))
    b = copy.deepcopy(a); b.cfg = copy.deepcopy(mc); b.cfg.circuit_dispatch = dispatch
    x = torch.randn(2, 40, 64)
    ya, la = a(x); yb, lb = b(x)
    (ya.square().sum() + la).backward(); (yb.square().sum() + lb).backward()
    assert (ya - yb).abs().max() < 1e-5
    for n in ("U", "W_gate", "V", "gate_query", "cell_keys"):
        assert (getattr(a, n).grad - getattr(b, n).grad).abs().max() < 1e-5, n
    assert a.gate_query.grad.norm() > 0 and a.cell_keys.grad.norm() > 0


# ---------------------------------------------------------------- dyn_coe_ucb
def test_ucb_idle_bookkeeping_and_bonus():
    gc = GroupingConfig(ucb_explore_coef=0.5, ucb_share_penalty=0.0, max_overlap=4)
    mc = ModelConfig(arm="dyn_coe_ucb", d_model=32, n_cells=256, n_circuits=4, circuit_size=32,
                     d_shared=8).apply_arm()
    f = DynamicCircuitFFN(mc, gc); f.reset_parameters(torch.Generator().manual_seed(0))
    with torch.no_grad():
        f.A.uniform_(0.5, 1.0); f.A_obs.fill_(50)
        f.A[:, :32] += 1.0             # every circuit wants the same 32 hot cells
    f.regroup()
    member = torch.zeros(f.N, dtype=torch.bool).scatter_(0, f.M.reshape(-1), True)
    assert (f.idle[member] == 0).all() and (f.idle[~member] == 1).all() and int(f.regroup_count) == 1
    plain = copy.deepcopy(f); plain.ucb = False
    ever_u = member.clone(); ever_p = member.clone()
    for _ in range(6):
        f.regroup(); plain.regroup()
        ever_u[f.M.reshape(-1)] = True; ever_p[plain.M.reshape(-1)] = True
    # identical affinities every regroup: plain top-m keeps picking the same cells, UCB rotates idle ones in
    assert int(ever_u.sum()) > int(ever_p.sum()), (int(ever_u.sum()), int(ever_p.sum()))
    assert f.idle.max() < 7


# ---------------------------------------------------------------- short training runs, no NaN
@pytest.mark.parametrize("arm", ["dyn_coe_ucb", "unipool_coe", "dyn_coe_gated"])
def test_short_training_no_nan(arm, tmp_path):
    mc = ModelConfig(arm=arm, **SMALL)
    tc = TrainConfig(total_steps=40, batch_size=8, grad_accum=1, seq_len=32, lr=3e-3, warmup_steps=5,
                     log_every=10, eval_every=39, eval_iters=2, ckpt_every=0, out_dir=str(tmp_path))
    model, hist = train(mc, GroupingConfig(**GSMALL), tc, verbose=False)
    losses = [h["loss"] for h in hist if "loss" in h]
    assert all(math.isfinite(l) for l in losses) and losses[-1] < losses[0]
    assert any("membership_churn_rate" in h for h in hist), "variants regroup in Phase A"
    for p in model.parameters():
        assert torch.isfinite(p).all()
    if arm == "unipool_coe":
        last = [h for h in hist if "xlayer_cell_set_jaccard" in h][-1]
        assert last["xlayer_cell_set_jaccard"] < 1.0
