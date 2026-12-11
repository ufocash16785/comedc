"""circuit_dispatch="batched" must equal "loop" (Step 2): forward, lb_loss, and every gradient, in fp32."""
import copy

import pytest
import torch

from config import ModelConfig, GroupingConfig
from model import DynamicCircuitFFN, CoMEv2

TOL = 1e-5


def pair(arm, stats_candidates=0, seed=0, **kw):
    mc = ModelConfig(arm=arm, d_model=128, n_cells=2048, n_circuits=16, circuit_size=128, d_shared=32,
                     circuit_dispatch="batched", bmm_max_pad=1e9, **kw).apply_arm()
    a = DynamicCircuitFFN(mc, GroupingConfig(stats_candidates=stats_candidates))
    a.reset_parameters(torch.Generator().manual_seed(seed))
    b = copy.deepcopy(a)
    b.cfg = copy.deepcopy(mc)
    b.cfg.circuit_dispatch = "loop"
    return a, b


def run(mod, x0):
    x = x0.clone().requires_grad_(True)
    y, lb = mod(x)
    (y.square().sum() + lb).backward()
    return y.detach(), lb.detach(), x.grad


@pytest.mark.parametrize("arm", ["dyn_coe", "dyn_flat", "coe_fixed"])
@pytest.mark.parametrize("swap", [False, True])
def test_batched_equals_loop(arm, swap):
    torch.manual_seed(0)
    a, b = pair(arm)
    a.train(); b.train()
    a.swap_rounds = b.swap_rounds = swap
    x0 = torch.randn(4, 64, 128, generator=torch.Generator().manual_seed(1))
    ya, la, gxa = run(a, x0)
    yb, lb, gxb = run(b, x0)
    assert a.last_impl == "batched" and b.last_impl == "loop"
    errs = {"y": (ya - yb).abs().max(), "lb": (la - lb).abs(), "x0": (gxa - gxb).abs().max()}
    for n in ("U", "W_gate", "V"):
        errs[n] = (getattr(a, n).grad - getattr(b, n).grad).abs().max()
    for t, (ra, rb) in enumerate(zip(a.routers, b.routers)):
        errs[f"router{t}"] = (ra.grad - rb.grad).abs().max()
    errs = {k: float(v) for k, v in errs.items()}
    print(arm, "swap" if swap else "", errs)
    assert all(torch.isfinite(torch.tensor(v)) for v in errs.values())
    assert max(errs.values()) < TOL, errs


def test_batched_stats_match_loop():
    """Member co-activation statistics are identical; candidate statistics are random draws in both paths,
    so only their coverage (which entries got observed) is checked."""
    a, b = pair("dyn_coe")
    a.train(); b.train(); a.collect_stats = b.collect_stats = True
    x0 = torch.randn(4, 64, 128, generator=torch.Generator().manual_seed(2))
    a(x0); b(x0)
    assert (a._stat_sum - b._stat_sum).abs().max() < TOL
    assert torch.equal(a._stat_cnt, b._stat_cnt)
    a.commit_stats(); b.commit_stats()
    assert torch.equal(a.A_obs, b.A_obs) and (a.A - b.A).abs().max() < TOL

    c, _ = pair("dyn_coe", stats_candidates=256)
    c.train(); c.collect_stats = True
    c(x0)
    member = torch.zeros(c.G, c.N, dtype=torch.bool).scatter_(1, c.M, True).view(-1)
    assert (c._stat_cnt.view(-1)[~member] > 0).sum() > 0, "batched path must also score non-member candidates"
    assert torch.isfinite(c._stat_sum).all()


def test_fallback_to_loop_when_routing_is_unbalanced():
    a, _ = pair("dyn_coe")
    a.cfg.bmm_max_pad = 1.0           # any padding at all -> loop
    a(torch.randn(2, 32, 128))
    assert a.last_impl == "loop"


def test_full_model_batched_equals_loop():
    mc = ModelConfig(arm="dyn_coe", vocab_size=256, n_layer=4, d_model=128, n_head=4, d_ff_dense=256,
                     max_seq_len=64, come_layers=[1, 3], n_cells=2048, n_circuits=16, circuit_size=128,
                     d_shared=32, circuit_dispatch="batched", bmm_max_pad=1e9)
    ma = CoMEv2(copy.deepcopy(mc).apply_arm(), GroupingConfig(), seed=3)
    mb = copy.deepcopy(ma)
    for m_ in mb.come_modules():
        m_.cfg = copy.deepcopy(m_.cfg); m_.cfg.circuit_dispatch = "loop"
    x = torch.randint(0, 256, (2, 48), generator=torch.Generator().manual_seed(4))
    _, la, lba = ma(x, x); (la + 0.01 * lba).backward()
    _, lb, lbb = mb(x, x); (lb + 0.01 * lbb).backward()
    assert abs(la.item() - lb.item()) < TOL and abs(lba.item() - lbb.item()) < TOL
    worst = max(float((pa.grad - pb.grad).abs().max()) for pa, pb in zip(ma.parameters(), mb.parameters())
                if pa.grad is not None)
    assert worst < TOL, worst
