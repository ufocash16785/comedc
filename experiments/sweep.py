"""One 400-step small dyn_coe run.  usage: sweep.py <markov|topic|text> <seed> <share_penalty> [gate_mult] [schedule:final]
gate_mult: omitted -> default (G, the post-review gate); 1 -> pre-review gate.  schedule e.g. cosine:0.3"""
import sys, json, torch
from config import *; from train import train
torch.set_num_threads(1)
data, seed, sp = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
gate = float(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
sched, final = (sys.argv[5].split(":") + ["0"])[:2] if len(sys.argv) > 5 else ("constant", "0")
import os
arm = os.environ.get("SWEEP_ARM", "dyn_coe")
mc = ModelConfig(arm=arm, peer_heads=4, peer_topk=16, vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256,
                 max_seq_len=128, come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64, d_shared=32,
                 circuit_gate_mult=gate)
gc = GroupingConfig(regroup_every=40, stats_candidates=256, stats_tokens_per_circuit=32, share_penalty=sp,
                    share_penalty_schedule=sched, share_penalty_final=float(final))
D = "/home/user/exp/data"
tb, vb = (None, None) if data == "markov" else (f"{D}/{data}_train.bin", f"{D}/{data}_val.bin")
tc = TrainConfig(total_steps=400, batch_size=16, grad_accum=1, seq_len=64, lr=float(__import__("os").environ.get("SWEEP_LR", "3e-3")), warmup_steps=30, seed=seed,
                 log_every=40, eval_every=399, eval_iters=20, ckpt_every=0, train_bin=tb, val_bin=vb,
                 out_dir=f"/tmp/sw_{data}_{seed}_{sp}_{gate}_{sched}{final}")
_, h = train(mc, gc, tc, verbose=False)
s = [x for x in h if "loss" in x]; e = [x for x in h if "val_loss" in x]; ch = [x["membership_churn_rate"] for x in s if "membership_churn_rate" in x]
mean = lambda k: round(sum(x[k] for x in s) / len(s), 4)
print(json.dumps({"data": data, "seed": seed, "sp": sp, "gate": gate or "G", "sched": f"{sched}:{final}",
    "lr": tc.lr, "clip_mean": mean("clip_scale"), "val": round(e[-1]["val_loss"], 4), "swap": round(e[-1].get("swap_penalty", float("nan")), 4),
    "cov": round(s[-1]["cell_coverage_frac"], 4), "cov_traj": [round(x["cell_coverage_frac"], 3) for x in s],
    "arm": arm, "jac": round(s[-1].get("circuit_overlap_jaccard", float("nan")), 4), "churn": [round(c, 3) for c in ch],
    "cell_gn": mean("cell_pool_grad_norm"), "router_gn": mean("circuit_router_grad_norm")}), flush=True)
