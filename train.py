"""CoME v2.0 training loop with the spec's monitoring (spec 2.2 annealing, 3.2 metrics, 3.3 grad norms).

Usage (4090, first throughput check on layers [4, 8]):
    python train.py --come_layers 4,8 --train_bin data/train.bin --val_bin data/val.bin
Full run:
    python train.py --train_bin data/train.bin --val_bin data/val.bin
Control arms:  --arm dyn_flat | coe_fixed | peer_free | dense | dense_iso
Variants:      --arm dyn_coe_ucb | unipool_coe | dyn_coe_gated | proto_coe | core_sat_coe
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from config import ModelConfig, GroupingConfig, TrainConfig, to_dict
from model import CoMEv2


# --------------------------------------------------------------------------- data
class TokenData:
    """nanoGPT-style flat uint16 token file; falls back to a synthetic Markov stream."""

    def __init__(self, path, vocab_size, seed, synth_vocab=512, synth_branch=4):
        self.path = path
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        if path is None:
            # Synthetic: each token has `synth_branch` equally likely successors -> optimal loss = ln(branch).
            v = min(synth_vocab, vocab_size)
            self.synth_v = v
            self.succ = self.rng.integers(0, v, size=(v, synth_branch))
            self.synth_branch = synth_branch

    def batch(self, B, T, device):
        if self.path is not None:
            data = np.memmap(self.path, dtype=np.uint16, mode="r")
            ix = self.rng.integers(0, len(data) - T - 1, size=B)
            x = np.stack([data[i:i + T + 1].astype(np.int64) for i in ix])
        else:
            x = np.empty((B, T + 1), dtype=np.int64)
            x[:, 0] = self.rng.integers(0, self.synth_v, size=B)
            choice = self.rng.integers(0, self.synth_branch, size=(B, T))
            for t in range(T):
                x[:, t + 1] = self.succ[x[:, t], choice[:, t]]
        x = torch.from_numpy(x)
        return x[:, :-1].to(device), x[:, 1:].to(device)


# --------------------------------------------------------------------------- helpers
def lr_at(step, tc: TrainConfig):
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    prog = min(1.0, (step - tc.warmup_steps) / max(1, tc.total_steps - tc.warmup_steps))
    return tc.lr * (tc.min_lr_frac + (1 - tc.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


def grad_norm(params):
    gs = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.stack(gs).norm()) if gs else 0.0


def build_optimizer(model, tc: TrainConfig, cell_pool_wd: float):
    groups = model.param_groups()
    decay, no_decay = [], []
    for p in groups["backbone"] + groups["circuit_router"]:
        (decay if p.dim() >= 2 and not getattr(p, "no_weight_decay", False) else no_decay).append(p)
    param_groups = [
        {"params": decay, "weight_decay": tc.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if groups["cell_pool"]:
        # DEFAULT: no weight decay on the cell pool. Cells outside every circuit get no gradient,
        # and decoupled decay would silently shrink them while they wait to be regrouped in
        # (spec 2.1: incoming cells keep their pool weights, "not reset to zero").
        param_groups.append({"params": groups["cell_pool"], "weight_decay": cell_pool_wd})
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(param_groups, lr=tc.lr, betas=tc.betas, fused=fused)


@torch.no_grad()
def evaluate(model, data, tc, device, ctx, iters, swap_rounds=False):
    model.eval()
    for m in model.come_modules():
        m.swap_rounds = swap_rounds
    losses = []
    for _ in range(iters):
        x, y = data.batch(tc.batch_size, tc.seq_len, device)
        with ctx:
            _, loss, _ = model(x, y)
        losses.append(float(loss))
    for m in model.come_modules():
        m.swap_rounds = False
    model.train()
    return float(np.mean(losses))


def structure_summary(model):
    """Average the per-layer structural metrics, and keep the per-layer values too."""
    per = [m.structure_metrics() for m in model.come_modules()]
    if not per:
        return {}
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out["per_layer_coverage"] = [round(p["cell_coverage_frac"], 4) for p in per]
    out.update(model.cross_layer_metrics())
    return out


# --------------------------------------------------------------------------- train
def train(mc: ModelConfig, gc: GroupingConfig, tc: TrainConfig, cell_pool_wd=0.0, verbose=True):
    mc.apply_arm()
    torch.manual_seed(tc.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[tc.dtype]
    ctx = torch.autocast(device_type=device, dtype=dtype) if (device == "cuda" and dtype != torch.float32) \
        else torch.autocast(device_type="cpu", enabled=False)

    model = CoMEv2(mc, gc, seed=tc.seed).to(device)
    groups = model.param_groups()
    opt = build_optimizer(model, tc, cell_pool_wd)
    fwd = torch.compile(model) if tc.compile else model

    train_data = TokenData(tc.train_bin, mc.vocab_size, tc.seed)
    val_data = TokenData(tc.val_bin, mc.vocab_size, tc.seed + 1) if tc.val_bin else \
        (TokenData(None, mc.vocab_size, tc.seed) if tc.train_bin is None else train_data)
    if tc.train_bin is None and tc.val_bin is None:
        val_data.succ = train_data.succ  # same synthetic language, fresh samples

    os.makedirs(tc.out_dir, exist_ok=True)
    log_f = open(os.path.join(tc.out_dir, "log.jsonl"), "a")
    with open(os.path.join(tc.out_dir, "config.json"), "w") as f:
        json.dump(to_dict(mc, gc, tc), f, indent=2, default=str)
    pc = model.count_params()
    if verbose:
        print(f"[params] {pc}")

    phase_b_start = int(gc.phase_a_frac * tc.total_steps)
    regroup_enabled = mc.arm in ("dyn_coe", "dyn_flat", "dyn_coe_ucb", "unipool_coe", "dyn_coe_gated",
                               "proto_coe", "core_sat_coe") \
        and len(model.come_modules()) > 0
    history = []
    t0 = time.time()
    tokens_since = 0
    last_churn = None

    for step in range(tc.total_steps):
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            g["lr"] = lr
        collect = regroup_enabled and step < phase_b_start and step % gc.stats_every == 0
        for m in model.come_modules():
            m.collect_stats = collect

        loss_acc, lb_acc = 0.0, 0.0
        for _ in range(tc.grad_accum):
            x, y = train_data.batch(tc.batch_size, tc.seq_len, device)
            with ctx:
                _, loss, lb = fwd(x, y)
                total = loss + tc.lb_coef * lb        # LB loss active from step 1 (spec 3.2)
            (total / tc.grad_accum).backward()
            loss_acc += loss.item() / tc.grad_accum
            lb_acc += lb.item() / tc.grad_accum
            tokens_since += x.numel()

        # separate grad-norm monitoring (spec 3.3), measured BEFORE clipping
        gn = {f"{k}_grad_norm": grad_norm(v) for k, v in
              (("backbone", groups["backbone"]), ("circuit_router", groups["circuit_router"]),
               ("cell_pool", groups["cell_pool"]))}
        total_norm = math.sqrt(sum(v ** 2 for v in gn.values()))
        clip_scale = min(1.0, tc.grad_clip / (total_norm + 1e-6))
        if clip_scale < 1.0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(clip_scale)
        opt.step()
        opt.zero_grad(set_to_none=True)

        # slow timescale: EMA co-activation + regroup every T steps during Phase A only (spec 2.1, 2.2)
        regroup_info = None
        if collect:
            for m in model.come_modules():
                m.commit_stats()
        if regroup_enabled and step > 0 and step % gc.regroup_every == 0 and step < phase_b_start:
            outs = [m.regroup(progress=step / max(1, phase_b_start)) for m in model.come_modules()]
            churns = [o["membership_churn_rate"] for o in outs]
            last_churn = float(np.mean(churns))
            regroup_info = {"membership_churn_rate": last_churn, "share_penalty": outs[0]["share_penalty"],
                            "per_layer_churn": [round(c, 4) for c in churns]}
            for key in ("core_churn", "sat_churn_rate"):
                if key in outs[0]:
                    regroup_info[key] = float(np.mean([o[key] for o in outs]))

        if step % tc.log_every == 0 or regroup_info or step == tc.total_steps - 1:
            dt = time.time() - t0
            rec = {"step": step, "phase": "A" if step < phase_b_start else "B", "lr": lr,
                   "loss": loss_acc, "lb_loss": lb_acc, **gn, "total_grad_norm": total_norm,
                   "clip_scale": clip_scale, "tokens_per_s": tokens_since / max(dt, 1e-9),
                   "circuit_dispatch": getattr(model.come_modules()[0], "last_impl", None) if model.come_modules() else None}
            rec.update(structure_summary(model))
            if model.come_modules():
                rs = [m.pop_routing_stats() for m in model.come_modules()]
                if rs[0].get("router_usage_entropy"):
                    rec["router_usage_entropy"] = rs[0]["router_usage_entropy"]   # first CoME layer, per round
                    rec["router_max_load"] = rs[0]["router_max_load"]
                asym = [r["cross_round_asymmetry"] for r in rs if "cross_round_asymmetry" in r]
                if asym:
                    rec["cross_round_asymmetry"] = float(np.mean(asym))
            if regroup_info:
                rec.update(regroup_info)
            elif last_churn is not None:
                rec["last_membership_churn_rate"] = last_churn
            history.append(rec)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if verbose:
                msg = (f"step {step:5d} [{rec['phase']}] loss {loss_acc:.4f} lb {lb_acc:.4f} "
                       f"gn(bb/rt/cell) {gn['backbone_grad_norm']:.3f}/{gn['circuit_router_grad_norm']:.3f}/"
                       f"{gn['cell_pool_grad_norm']:.3f} clip {clip_scale:.3f}")
                if "circuit_overlap_jaccard" in rec:
                    msg += f" jac {rec['circuit_overlap_jaccard']:.3f}"
                if "cell_coverage_frac" in rec:
                    msg += f" cov {rec['cell_coverage_frac']:.3f}"
                if regroup_info:
                    msg += f" churn {regroup_info['membership_churn_rate']:.3f}"
                msg += f" tok/s {rec['tokens_per_s']:.0f}"
                print(msg, flush=True)
            t0, tokens_since = time.time(), 0

        if tc.eval_every and step > 0 and (step % tc.eval_every == 0 or step == tc.total_steps - 1):
            vl = evaluate(model, val_data, tc, device, ctx, tc.eval_iters)
            ev = {"step": step, "val_loss": vl, "val_ppl": math.exp(min(vl, 50))}
            if mc.n_rounds >= 2 and model.come_modules():   # spec 4 gate 2: swapping round order should hurt
                vs = evaluate(model, val_data, tc, device, ctx, tc.eval_iters, swap_rounds=True)
                ev.update({"val_loss_swapped_rounds": vs, "swap_penalty": vs - vl})
            history.append(ev)
            log_f.write(json.dumps(ev) + "\n"); log_f.flush()
            if verbose:
                print(f"[eval] {ev}", flush=True)

        if tc.ckpt_every and step > 0 and step % tc.ckpt_every == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "config": to_dict(mc, gc, tc)}, os.path.join(tc.out_dir, "ckpt.pt"))
    log_f.close()
    return model, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="dyn_coe", choices=["dyn_coe", "dyn_flat", "coe_fixed", "peer_free", "dense", "dense_iso",
                                                    "dyn_coe_ucb", "unipool_coe", "dyn_coe_gated", "proto_coe", "core_sat_coe"])
    ap.add_argument("--come_layers", default=None, help="comma list, e.g. 4,8")
    ap.add_argument("--n_circuits", type=int, default=None)
    ap.add_argument("--train_bin", default=None)
    ap.add_argument("--val_bin", default=None)
    ap.add_argument("--total_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--lr", type=float, default=None, help="default 3e-4 (spec v1.0 3.1)")
    ap.add_argument("--share_penalty", type=float, default=None)
    ap.add_argument("--share_penalty_schedule", default=None, choices=["constant", "linear", "cosine"])
    ap.add_argument("--share_penalty_final", type=float, default=None)
    ap.add_argument("--circuit_dispatch", default=None, choices=["loop", "batched"])
    a = ap.parse_args()
    mc, gc, tc = ModelConfig(arm=a.arm), GroupingConfig(), TrainConfig()
    if a.come_layers:
        mc.come_layers = [int(s) for s in a.come_layers.split(",")]
    if a.n_circuits:
        mc.n_circuits = a.n_circuits
    for k in ("train_bin", "val_bin", "total_steps", "batch_size", "grad_accum", "out_dir"):
        if getattr(a, k) is not None:
            setattr(tc, k, getattr(a, k))
    if a.lr is not None:
        tc.lr = a.lr
    for k in ("share_penalty", "share_penalty_schedule", "share_penalty_final"):
        if getattr(a, k) is not None:
            setattr(gc, k, getattr(a, k))
    if a.circuit_dispatch:
        mc.circuit_dispatch = a.circuit_dispatch
    tc.compile = a.compile
    train(mc, gc, tc)


if __name__ == "__main__":
    main()
