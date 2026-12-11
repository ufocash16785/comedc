"""CPU smoke test for CoME v2.0.

1. Parameter counts of the full-size configs (dense baseline must match spec: 84.95M / 123.55M).
2. Full-size DynCircuit-CoE forward + backward on a tiny batch: shapes, finite loss, gradients reach
   backbone, routers and cell pool; only member cells get gradient.
3. Regroup invariants: m unique cells per circuit, overlap <= r_max, churn computed.
4. Small model trained on a synthetic Markov language: loss goes down, regrouping in Phase A,
   membership table frozen in Phase B, all spec metrics logged.
5. Control arms (dyn_flat, coe_fixed, peer_free, dense) run a few steps.
6. PEER-CoE-Free: product-key retrieval is the exact top-k, only picked cells get gradient, full-size
   forward/backward, and the same 400-step synthetic run as section 4 for a side-by-side comparison.
"""
import json
import math
import sys
import time

import torch

from config import ModelConfig, GroupingConfig, TrainConfig
from model import CoMEv2, PeerFreeFFN
from train import train

torch.set_num_threads(4)
report = {}


def fmt(n):
    return f"{n / 1e6:.2f}M"


# ---------------------------------------------------------------- 1. parameter counts
print("== 1. parameter counts (full size) ==")
for name, kw in [("dense (Std-Transformer)", dict(arm="dense")),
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
    if name.startswith("dense"):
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
                               "fwd_bwd_seconds_cpu": round(dt, 1)}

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
for arm in ["dyn_flat", "coe_fixed", "peer_free", "dense"]:
    mc_a = ModelConfig(**{**mc.__dict__, "arm": arm, "come_layers": [1, 3], "peer_heads": 4, "peer_topk": 16})
    tc_a = TrainConfig(**{**tc.__dict__, "total_steps": 60, "eval_every": 0, "log_every": 59,
                          "out_dir": f"/tmp/come_smoke_{arm}"})
    m_a, h_a = train(mc_a, GroupingConfig(**gc.__dict__), tc_a, verbose=False)
    s = [h for h in h_a if "loss" in h]
    report[f"arm::{arm}"] = {"loss_first": round(s[0]["loss"], 4), "loss_last": round(s[-1]["loss"], 4),
                             "rounds": mc_a.n_rounds, "k_grp": mc_a.k_grp,
                             "params": m_a.count_params()["total"]}
    if arm in ("coe_fixed", "peer_free"):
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

with open("/tmp/come_smoke/report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)
print("\nALL SMOKE CHECKS PASSED")
