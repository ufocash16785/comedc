"""CPU smoke test for CoME v2.0.

1. Parameter counts of the full-size configs (dense baseline must match spec: 84.95M / 123.55M).
2. Full-size DynCircuit-CoE forward + backward on a tiny batch: shapes, finite loss, gradients reach
   backbone, routers and cell pool; only member cells get gradient.
3. Regroup invariants: m unique cells per circuit, overlap <= r_max, churn computed.
4. Small model trained on a synthetic Markov language: loss goes down, regrouping in Phase A,
   membership table frozen in Phase B, all spec metrics logged.
5. Control arms (dyn_flat, coe_fixed, peer_free, dense, dense_iso) run a few steps.
7. Code-review checks: bmm == loop (outputs, grads, member stats), circuit gate scale before/after
   (circuit_gate_mult=1 reproduces the old 1/G scale), share_penalty schedule.
6. PEER-CoE-Free: product-key retrieval is the exact top-k, only picked cells get gradient, full-size
   forward/backward, and the same 400-step synthetic run as section 4 for a side-by-side comparison.
"""
import json
import copy
import math
import sys
import time

import torch

from config import ModelConfig, GroupingConfig, TrainConfig
from model import CoMEv2, PeerFreeFFN, DynamicCircuitFFN
from train import train

torch.set_num_threads(4)
report = {}


def fmt(n):
    return f"{n / 1e6:.2f}M"


# ---------------------------------------------------------------- 1. parameter counts
print("== 1. parameter counts (full size) ==")
for name, kw in [("dense (Std-Transformer)", dict(arm="dense")),
                 ("dense_iso layers [4,8]", dict(arm="dense_iso", come_layers=[4, 8])),
                 ("dense_iso layers [1,3,5,7,9,11]", dict(arm="dense_iso")),
                 ("dyn_coe layers [4,8]", dict(arm="dyn_coe", come_layers=[4, 8])),
                 ("dyn_coe layers [1,3,5,7,9,11]", dict(arm="dyn_coe")),
                 ("peer_free layers [4,8]", dict(arm="peer_free", come_layers=[4, 8])),
                 ("peer_free layers [1,3,5,7,9,11]", dict(arm="peer_free"))]:
    mc = ModelConfig(**kw).apply_arm()
    model = CoMEv2(mc, GroupingConfig())
    pc = model.count_params()
    report[f"params::{name}"] = {k: (fmt(v) if isinstance(v, int) and v > 10000 else v) for k, v in pc.items()}
    print(f"{name:32s} total {fmt(pc['total'])}  non-emb {fmt(pc['non_embedding'])}  "
          f"cell pool {fmt(pc['cell_pool'])}  routers {pc['circuit_router']}  "
          f"active cells/token/layer {pc['active_cells_per_token_per_layer']}")
    if name.startswith("dense_iso"):
        report[f"params::{name}"]["ffn_width_by_layer"] = [
            [mod.out_features for mod in b.ffn.modules() if isinstance(mod, torch.nn.Linear)][0] for b in model.blocks]
        print("   FFN width by layer:", report[f"params::{name}"]["ffn_width_by_layer"])
        for i, w in enumerate(report[f"params::{name}"]["ffn_width_by_layer"]):
            assert w == (1280 if i in mc.come_layers else 2048), (i, w)
        assert not model.come_modules()
    elif name.startswith("dense"):
        assert abs(pc["non_embedding"] / 1e6 - 84.95) < 0.01, pc
        assert abs(pc["total"] / 1e6 - 123.55) < 0.01, pc
    del model
for L in ("[4,8]", "[1,3,5,7,9,11]"):
    a = int(float(report[f"params::dyn_coe layers {L}"]["total"][:-1]) * 1e6)
    b = int(float(report[f"params::peer_free layers {L}"]["total"][:-1]) * 1e6)
    print(f"peer_free vs dyn_coe total params, layers {L}: {100 * (b - a) / a:+.2f}%")
    assert abs(b - a) / a < 0.01, "PEER-CoE-Free must stay within 1% of the main arm's parameter count"

# ---------------------------------------------------------------- 2. full-size fwd/bwd
print("\n== 2. full-size dyn_coe forward/backward (B=2, T=64, CPU) ==")
mc = ModelConfig(arm="dyn_coe").apply_arm()
gc = GroupingConfig()
model = CoMEv2(mc, gc, seed=0)
cm = model.come_modules()[0]
print("U/W_gate/V:", tuple(cm.U.shape), " M:", tuple(cm.M.shape), " A:", tuple(cm.A.shape),
      " routers:", [tuple(r.shape) for r in cm.routers])
with torch.no_grad(): print("init std  U %.5f  W_gate %.5f  V %.6f  (spec: 1/sqrt(d)=%.5f, 1/sqrt(C*k*m*d)=%.6f)" % (
    cm.U.std(), cm.W_gate.std(), cm.V.std(), 1 / math.sqrt(768), 1 / math.sqrt(2 * 1 * 512 * 768)))
x = torch.randint(0, mc.vocab_size, (2, 64))
y = torch.randint(0, mc.vocab_size, (2, 64))
for m in model.come_modules():
    m.collect_stats = True
t = time.time()
logits, loss, lb = model(x, y)
(loss + 0.01 * lb).backward()
dt = time.time() - t
assert logits.shape == (2, 64, mc.vocab_size)
assert torch.isfinite(loss) and torch.isfinite(lb)
print(f"logits {tuple(logits.shape)}  loss {loss.item():.4f} (ln V = {math.log(mc.vocab_size):.4f})  "
      f"lb {lb.item():.4f}  fwd+bwd {dt:.1f}s")
groups = model.param_groups()
gns = {k: float(torch.stack([p.grad.norm() for p in v if p.grad is not None]).norm()) for k, v in groups.items()}
print("grad norms:", {k: round(v, 5) for k, v in gns.items()})
assert all(v > 0 for v in gns.values())
member = torch.zeros(mc.n_cells, dtype=torch.bool)
member[cm.M.reshape(-1)] = True
row_has_grad = cm.U.grad.abs().sum(1) > 0
assert not row_has_grad[~member].any(), "non-member cells must get no gradient"
print(f"cells with gradient: {int(row_has_grad.sum())} / members {int(member.sum())}")
for m in model.come_modules():
    m.commit_stats()
print(f"A entries observed after 1 step: {int((cm.A_obs > 0).sum())} / {cm.A_obs.numel()}")
report["full_size_fwd_bwd"] = {"loss": round(loss.item(), 4), "lb": round(lb.item(), 4),
                               "grad_norms": {k: round(v, 5) for k, v in gns.items()},
                               "fwd_bwd_seconds_cpu": round(dt, 1), "circuit_impl_used": cm.last_impl}

print("-- same step with circuit_gate_mult=1.0 (the pre-review gate, s_{t,g} ~ 1/G) --")
m_old = CoMEv2(ModelConfig(arm="dyn_coe", circuit_gate_mult=1.0).apply_arm(), gc, seed=0)
_, loss_o, lb_o = m_old(x, y)
(loss_o + 0.01 * lb_o).backward()
gns_old = {k: float(torch.stack([p.grad.norm() for p in v if p.grad is not None]).norm())
           for k, v in m_old.param_groups().items()}
print("grad norms (gate x1, old):", {k: round(v, 5) for k, v in gns_old.items()})
print("grad norms (gate x G, new):", {k: round(v, 5) for k, v in gns.items()})
report["gate_scale_full_size"] = {"old_gate_x1": {k: round(v, 5) for k, v in gns_old.items()},
                                  "new_gate_xG": {k: round(v, 5) for k, v in gns.items()},
                                  "cell_pool_ratio": round(gns["cell_pool"] / gns_old["cell_pool"], 2),
                                  "router_ratio": round(gns["circuit_router"] / gns_old["circuit_router"], 2)}
del m_old

# ---------------------------------------------------------------- 3. regroup invariants
print("\n== 3. regroup invariants (full-size layer, random affinities) ==")
with torch.no_grad():
    cm.A.uniform_(0, 1); cm.A_obs.fill_(10)
    hot = torch.randperm(mc.n_cells)[:300]
    cm.A[:, hot] += 5.0          # every circuit wants the same 300 hot cells -> cap must bite
old = cm.M.clone()
info = cm.regroup()
sm = cm.structure_metrics()
for g in range(mc.n_circuits):
    assert cm.M[g].unique().numel() == mc.circuit_size
assert sm["cell_max_overlap"] <= gc.max_overlap
print("regroup:", info, sm)
report["regroup_invariants"] = {**info, **sm}
del model

# ---------------------------------------------------------------- 4. small model training
print("\n== 4. small dyn_coe training on synthetic Markov data (optimal loss ln 4 = 1.386) ==")
mc = ModelConfig(arm="dyn_coe", vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256,
                 max_seq_len=128, come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64,
                 d_shared=32)
gc = GroupingConfig(regroup_every=40, phase_a_frac=0.7, max_overlap=4, stats_candidates=256,
                    stats_tokens_per_circuit=32)
tc = TrainConfig(total_steps=400, batch_size=16, grad_accum=1, seq_len=64, lr=3e-3, warmup_steps=30,
                 log_every=40, eval_every=200, eval_iters=10, ckpt_every=0, out_dir="/tmp/come_smoke")
model, hist = train(mc, gc, tc)
steps = [h for h in hist if "loss" in h]
first, last = steps[0]["loss"], steps[-1]["loss"]
evals = [h for h in hist if "val_loss" in h]
print(f"train loss {first:.3f} -> {last:.3f}; final val {evals[-1]['val_loss']:.3f}")
assert last < first - 2.0, "loss did not go down"
regroups = [h for h in hist if "membership_churn_rate" in h]
assert regroups and all(h["phase"] == "A" for h in regroups)
# Phase B: membership frozen (no regroup at or after 70% of steps)
assert max(h["step"] for h in regroups) < int(gc.phase_a_frac * tc.total_steps)
report["small_training"] = {
    "loss_first": round(first, 4), "loss_last": round(last, 4), "val": evals[-1],
    "churn_by_regroup": [round(h["membership_churn_rate"], 4) for h in regroups],
    "final_structure": {k: steps[-1][k] for k in ("circuit_overlap_jaccard", "cell_coverage_frac",
                                                   "router_usage_entropy", "cross_round_asymmetry")
                        if k in steps[-1]},
}
print("churn per regroup:", report["small_training"]["churn_by_regroup"])

# ---------------------------------------------------------------- 5. control arms
print("\n== 5. control arms, 60 steps each ==")
for arm in ["dyn_flat", "coe_fixed", "peer_free", "dense", "dense_iso"]:
    mc_a = ModelConfig(**{**mc.__dict__, "arm": arm, "come_layers": [1, 3], "peer_heads": 4, "peer_topk": 16})
    tc_a = TrainConfig(**{**tc.__dict__, "total_steps": 60, "eval_every": 0, "log_every": 59,
                          "out_dir": f"/tmp/come_smoke_{arm}"})
    m_a, h_a = train(mc_a, GroupingConfig(**gc.__dict__), tc_a, verbose=False)
    s = [h for h in h_a if "loss" in h]
    report[f"arm::{arm}"] = {"loss_first": round(s[0]["loss"], 4), "loss_last": round(s[-1]["loss"], 4),
                             "rounds": mc_a.n_rounds, "k_grp": mc_a.k_grp,
                             "params": m_a.count_params()["total"]}
    if arm in ("coe_fixed", "peer_free", "dense", "dense_iso"):
        assert not any("membership_churn_rate" in h for h in h_a)
    print(arm, report[f"arm::{arm}"])

# ---------------------------------------------------------------- 6. PEER-CoE-Free
print("\n== 6. PEER-CoE-Free checks ==")
small = PeerFreeFFN(ModelConfig(arm="peer_free", d_model=64, n_cells=1024, circuit_size=64, peer_heads=4,
                                peer_topk=16, d_shared=16).apply_arm(), GroupingConfig())
small.reset_parameters(torch.Generator().manual_seed(1))
xq = torch.randn(200, 64)
cells, w, lb0 = small.retrieve(xq, 0)
q = (xq @ small.queries[0]).view(200, 4, 32)
full = ((q[..., :16] @ small.keys1[0].t())[..., :, None] + (q[..., 16:] @ small.keys2[0].t())[..., None, :]).flatten(-2)
exact = bool((cells.sort(-1).values == full.topk(16, -1).indices.sort(-1).values).all())
assert exact, "product-key top-k must equal brute-force top-k over all N cells"
print(f"product-key top-k == brute-force top-k over all cells: {exact}; lb at init {lb0.item():.4f} (1.0 = balanced)")

mc_p = ModelConfig(arm="peer_free").apply_arm()
model = CoMEv2(mc_p, GroupingConfig(), seed=0)
pm = model.come_modules()[0]
x = torch.randint(0, mc_p.vocab_size, (2, 64)); y = torch.randint(0, mc_p.vocab_size, (2, 64))
t = time.time()
logits, loss, lb = model(x, y)
(loss + 0.01 * lb).backward()
dt = time.time() - t
assert torch.isfinite(loss) and torch.isfinite(lb)
gns = {k: float(torch.stack([p.grad.norm() for p in v if p.grad is not None]).norm())
       for k, v in model.param_groups().items()}
assert all(v > 0 for v in gns.values())
picked = pm._usage.sum(0) > 0
has_grad = pm.U.grad.abs().sum(1) > 0
assert not has_grad[~picked].any(), "cells that no token picked must get no gradient"
print(f"full-size peer_free: loss {loss.item():.4f} lb {lb.item():.4f} fwd+bwd {dt:.1f}s  "
      f"grad norms {({k: round(v, 5) for k, v in gns.items()})}  cells with gradient {int(has_grad.sum())} "
      f"/ picked {int(picked.sum())} / N {mc_p.n_cells}")
report["peer_free_checks"] = {"product_key_exact": exact, "lb_init_small": round(lb0.item(), 4),
                              "full_size_loss": round(loss.item(), 4), "full_size_lb": round(lb.item(), 4),
                              "grad_norms": {k: round(v, 5) for k, v in gns.items()},
                              "fwd_bwd_seconds_cpu": round(dt, 1)}
del model

print("\n-- same 400-step synthetic run as section 4, arm peer_free --")
mc_p = ModelConfig(**{**mc.__dict__, "arm": "peer_free", "peer_heads": 4, "peer_topk": 16})
tc_p = TrainConfig(**{**tc.__dict__, "out_dir": "/tmp/come_smoke_peer_free_400"})
_, hist_p = train(mc_p, GroupingConfig(**gc.__dict__), tc_p)
sp = [h for h in hist_p if "loss" in h]
ep = [h for h in hist_p if "val_loss" in h]
assert sp[-1]["loss"] < sp[0]["loss"] - 2.0
assert not any("membership_churn_rate" in h for h in hist_p)
tps = lambda hs: sum(h["tokens_per_s"] for h in hs[1:]) / max(1, len(hs) - 1)
report["peer_free_vs_dyn_coe_400"] = {
    "dyn_coe": {"loss_last": round(last, 4), "val_loss": round(evals[-1]["val_loss"], 4),
                "swap_penalty": round(evals[-1]["swap_penalty"], 4), "tokens_per_s_cpu": round(tps(steps))},
    "peer_free": {"loss_last": round(sp[-1]["loss"], 4), "val_loss": round(ep[-1]["val_loss"], 4),
                  "swap_penalty": round(ep[-1]["swap_penalty"], 4), "tokens_per_s_cpu": round(tps(sp)),
                  "cell_coverage_frac_last_window": sp[-1].get("cell_coverage_frac"),
                  "router_usage_entropy": sp[-1].get("router_usage_entropy")},
}
print(json.dumps(report["peer_free_vs_dyn_coe_400"], indent=1))

# ---------------------------------------------------------------- 7. code-review checks
print("\n== 7. code-review checks ==")
eq = {}
for arm in ["dyn_coe", "dyn_flat"]:
    mce = ModelConfig(arm=arm, d_model=128, n_cells=2048, n_circuits=16, circuit_size=128, d_shared=32,
                      bmm_max_pad=1e9).apply_arm()
    a = DynamicCircuitFFN(mce, GroupingConfig(stats_candidates=0)); a.reset_parameters(torch.Generator().manual_seed(3))
    with torch.no_grad():
        a.V.mul_(30)                     # trained-like output scale, so differences would show
    b = copy.deepcopy(a); b.cfg = copy.deepcopy(mce); b.cfg.circuit_impl = "loop"
    a.train(); b.train(); a.collect_stats = b.collect_stats = True
    xe = torch.randn(4, 64, 128)
    ya, la = a(xe); yb, lb_ = b(xe)
    assert a.last_impl == "bmm" and b.last_impl == "loop"
    (ya.square().sum() + la).backward(); (yb.square().sum() + lb_).backward()
    r = {"out_max_abs_diff": (ya - yb).abs().max().item(),
         "grad_rel_diff_max": max(((getattr(a, n).grad - getattr(b, n).grad).norm() / getattr(b, n).grad.norm()).item()
                                  for n in ("U", "W_gate", "V")),
         "router_grad_rel_diff": max(((pa.grad - pb.grad).norm() / pb.grad.norm()).item()
                                     for pa, pb in zip(a.routers, b.routers) if pb.grad.norm() > 0),
         "member_stats_max_diff": (a._stat_sum - b._stat_sum).abs().max().item()}
    assert r["out_max_abs_diff"] < 1e-4 * max(1.0, ya.abs().max().item())
    assert r["grad_rel_diff_max"] < 1e-4 and r["router_grad_rel_diff"] < 1e-4 and r["member_stats_max_diff"] < 1e-5
    eq[arm] = r
print("bmm vs loop:", eq)
report["bmm_vs_loop"] = eq

# share_penalty schedule
cm_s = DynamicCircuitFFN(ModelConfig(arm="dyn_coe", d_model=64, n_cells=512, n_circuits=8, circuit_size=64,
                                     d_shared=16).apply_arm(),
                         GroupingConfig(share_penalty=1.0, share_penalty_schedule="cosine", share_penalty_final=0.3))
sched = [round(cm_s.share_penalty_at(p), 3) for p in (0, 0.25, 0.5, 0.75, 1.0)]
assert sched[0] == 1.0 and sched[-1] == 0.3 and all(x >= y for x, y in zip(sched, sched[1:]))
cm_s.gcfg.share_penalty_schedule = "constant"
assert cm_s.share_penalty_at(0.9) == 1.0
print("share_penalty cosine 1.0 -> 0.3 at p = 0, .25, .5, .75, 1:", sched)
report["share_penalty_schedule_cosine"] = sched

print("\n-- section 4 run again with circuit_gate_mult=1.0 (pre-review gate) --")
mc_o = ModelConfig(**{**mc.__dict__, "circuit_gate_mult": 1.0})
tc_o = TrainConfig(**{**tc.__dict__, "out_dir": "/tmp/come_smoke_gate1"})
_, hist_o = train(mc_o, GroupingConfig(**gc.__dict__), tc_o, verbose=False)
so = [h for h in hist_o if "loss" in h]
eo = [h for h in hist_o if "val_loss" in h]
pick = lambda h: {k: (round(h[k], 4) if isinstance(h.get(k), float) else h.get(k))
                  for k in ("cell_pool_grad_norm", "circuit_router_grad_norm", "cell_coverage_frac",
                            "circuit_overlap_jaccard") if k in h}
mean_of = lambda hs, k: round(sum(h[k] for h in hs if k in h) / max(1, sum(1 for h in hs if k in h)), 4)
report["gate_before_after_400"] = {
    "old_gate_x1": {"loss_last": round(so[-1]["loss"], 4), "val_loss": round(eo[-1]["val_loss"], 4),
                    "swap_penalty": round(eo[-1]["swap_penalty"], 4), **pick(so[-1]),
                    "mean_cell_pool_grad_norm": mean_of(so, "cell_pool_grad_norm"),
                    "mean_router_grad_norm": mean_of(so, "circuit_router_grad_norm")},
    "new_gate_xG": {"loss_last": round(last, 4), "val_loss": round(evals[-1]["val_loss"], 4),
                    "swap_penalty": round(evals[-1]["swap_penalty"], 4), **pick(steps[-1]),
                    "mean_cell_pool_grad_norm": mean_of(steps, "cell_pool_grad_norm"),
                    "mean_router_grad_norm": mean_of(steps, "circuit_router_grad_norm")},
    "peer_free": {"swap_penalty": round(ep[-1]["swap_penalty"], 4), **pick(sp[-1]),
                  "mean_cell_pool_grad_norm": mean_of(sp, "cell_pool_grad_norm"),
                  "mean_router_grad_norm": mean_of(sp, "circuit_router_grad_norm")},
}
print(json.dumps(report["gate_before_after_400"], indent=1))

with open("/tmp/come_smoke/report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)
print("\nALL SMOKE CHECKS PASSED")
