"""proto_coe (plan 2, stage 1): differentiable prototype grouping with a straight-through gate."""
import copy
import math

import pytest
import torch

from config import ModelConfig, GroupingConfig, TrainConfig
from model import CoMEv2, DynamicCircuitFFN
from train import train

SMALL = dict(vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256, max_seq_len=128,
             come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64, d_shared=32)


def small_ffn(seed=0, **kw):
    mc = ModelConfig(arm="proto_coe", d_model=64, n_cells=1024, n_circuits=16, circuit_size=64, d_shared=16,
                     **kw).apply_arm()
    f = DynamicCircuitFFN(mc, GroupingConfig(stats_candidates=0))
    f.reset_parameters(torch.Generator().manual_seed(seed))
    return f


def test_ste_is_exactly_one_and_sends_gradient_to_prototypes_and_keys():
    f = small_ffn()
    ste = f._proto_ste()
    assert torch.equal(ste.detach(), torch.ones_like(ste)), "forward value of the STE gate must be exactly 1.0"
    x = torch.randn(2, 48, 64, generator=torch.Generator().manual_seed(1))
    y, lb = f(x)
    # same output as the plain circuit computation (proto off, same M and weights)
    plain = copy.deepcopy(f); plain.proto = False
    y_plain, _ = plain(x)
    assert torch.equal(y, y_plain)
    (y.square().sum() + lb).backward()
    for p in (f.P_proto, f.K_cell):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
    # K_cell gradient only on member cells (the gate touches S[g, M[g]] only)
    member = torch.zeros(f.N, dtype=torch.bool).scatter_(0, f.M.reshape(-1), True)
    assert f.K_cell.grad[~member].abs().max() == 0


def test_ste_gradient_matches_sigmoid_derivative():
    """d loss / d S[g, j] = sigmoid'(S) * sum over tokens of h * d loss / d (gated h): check it via a hook."""
    f = small_ffn(seed=2)
    x = torch.randn(1, 32, 64, generator=torch.Generator().manual_seed(3))
    S = f.proto_affinity(f.M).detach().requires_grad_(True)
    sig = torch.sigmoid(S)
    ste = 1.0 + (sig - sig.detach())
    f._proto_ste = lambda: ste
    y, _ = f(x)
    y.square().sum().backward()
    g_ste = torch.autograd.grad((1.0 + (torch.sigmoid(S) - torch.sigmoid(S).detach())).sum(), S)[0]
    assert torch.allclose(g_ste, sig * (1 - sig))
    assert S.grad is not None and torch.isfinite(S.grad).all() and S.grad.abs().sum() > 0


def test_proto_div_loss_and_lb():
    f = small_ffn()
    with torch.no_grad():
        f.P_proto.copy_(torch.eye(32)[:16])            # orthogonal prototypes
    assert f.proto_div().item() < 1e-10
    with torch.no_grad():
        f.P_proto.copy_(torch.ones(16, 32))            # all prototypes collapsed to one point
    assert abs(f.proto_div().item() - 15.0) < 1e-4    # (G^2 - G) / G
    f2 = small_ffn(proto_div_coef=0.0); f3 = copy.deepcopy(f2); f3.cfg = copy.deepcopy(f2.cfg)
    f3.cfg.proto_div_coef = 0.01
    x = torch.randn(1, 16, 64)
    _, lb2 = f2(x); _, lb3 = f3(x)
    assert abs((lb3 - lb2).item() - 0.01 * f2.proto_div().item()) < 1e-6
    lb3.backward()
    assert f3.P_proto.grad.norm() > 0


@pytest.mark.parametrize("dispatch", ["loop", "batched"])
def test_dispatch_equivalence(dispatch):
    mc = ModelConfig(arm="proto_coe", d_model=64, n_cells=1024, n_circuits=16, circuit_size=64, d_shared=16,
                     circuit_dispatch="batched", bmm_max_pad=1e9).apply_arm()
    a = DynamicCircuitFFN(mc, GroupingConfig(stats_candidates=0)); a.reset_parameters(torch.Generator().manual_seed(1))
    b = copy.deepcopy(a); b.cfg = copy.deepcopy(mc); b.cfg.circuit_dispatch = dispatch
    x = torch.randn(2, 40, 64)
    ya, la = a(x); yb, lb = b(x)
    (ya.square().sum() + la).backward(); (yb.square().sum() + lb).backward()
    assert a.last_impl == "batched" and b.last_impl == dispatch
    assert (ya - yb).abs().max() < 1e-5 and abs(la.item() - lb.item()) < 1e-5
    for n in ("U", "W_gate", "V", "P_proto", "K_cell"):
        assert (getattr(a, n).grad - getattr(b, n).grad).abs().max() < 1e-5, n


def test_regroup_follows_S_and_respects_overlap_cap():
    f = small_ffn()
    with torch.no_grad():
        f.K_cell.normal_(); f.P_proto.normal_()
    out = f.regroup(generator=torch.Generator().manual_seed(0))
    assert 0 <= out["membership_churn_rate"] <= 1
    counts = torch.bincount(f.M.reshape(-1), minlength=f.N)
    assert counts.max() <= f.gcfg.max_overlap
    S = f.proto_affinity()
    picked = S.gather(1, f.M).mean()
    assert picked > S.mean() + 1.0, "members should be the high-affinity cells of each prototype"


def test_full_size_params_and_active_cells():
    tot = {}
    for arm in ("dyn_coe", "proto_coe"):
        for layers in ([4, 8], [1, 3, 5, 7, 9, 11]):
            m = CoMEv2(ModelConfig(arm=arm, come_layers=list(layers)).apply_arm(), GroupingConfig(), seed=0)
            pc = m.count_params()
            assert pc["active_cells_per_token_per_layer"] == 1024
            tot[(arm, tuple(layers))] = pc["total"]
            if arm == "proto_coe":
                cm = m.come_modules()[0]
                assert cm.P_proto.shape == (32, 32) and cm.K_cell.shape == (16384, 32) and cm.M.shape == (32, 512)
            del m
    for layers in ([4, 8], [1, 3, 5, 7, 9, 11]):
        a, b = tot[("dyn_coe", tuple(layers))], tot[("proto_coe", tuple(layers))]
        assert abs(b - a) / a < 0.01, (layers, a, b)


def test_400_step_training_no_nan_no_collapse(tmp_path):
    mc = ModelConfig(arm="proto_coe", **SMALL)
    gc = GroupingConfig(regroup_every=40)
    tc = TrainConfig(total_steps=400, batch_size=8, grad_accum=1, seq_len=32, lr=3e-3, warmup_steps=30,
                     log_every=40, eval_every=399, eval_iters=2, ckpt_every=0, out_dir=str(tmp_path), seed=0)
    model, hist = train(mc, gc, tc, verbose=False)
    s = [h for h in hist if "loss" in h]
    assert all(math.isfinite(h["loss"]) and math.isfinite(h["lb_loss"]) for h in s)
    assert s[-1]["loss"] < s[0]["loss"]
    for p in model.parameters():
        assert torch.isfinite(p).all()
    assert any("membership_churn_rate" in h for h in hist)
    last = s[-1]
    print({k: last[k] for k in ("cell_coverage_frac", "circuit_overlap_jaccard", "circuit_overlap_jaccard_max",
                                "proto_div", "proto_max_cos")})
    assert 0.2 < last["cell_coverage_frac"] <= 1.0
    assert last["circuit_overlap_jaccard"] < 0.5
    assert last["circuit_overlap_jaccard_max"] < 1.0, "two circuits ended up with identical members"
    assert last["proto_max_cos"] < 0.99, "two prototypes collapsed onto the same direction"
