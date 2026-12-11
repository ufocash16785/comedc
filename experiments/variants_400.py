"""One 400-step small-model CPU run of any arm on the local text data (same setup as sweep.py).
usage: variants_400.py <arm> <seed> [data=text] [key=value ...]   (key=value overrides GroupingConfig fields)
Prints one JSON line."""
import json
import math
import os
import sys

import torch

from config import ModelConfig, GroupingConfig, TrainConfig
from train import train

torch.set_num_threads(1)
arm, seed = sys.argv[1], int(sys.argv[2])
data = sys.argv[3] if len(sys.argv) > 3 and "=" not in sys.argv[3] else "text"
over = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
mc = ModelConfig(arm=arm, vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256, max_seq_len=128,
                 come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64, d_shared=32,
                 unipool_n_cells=2048, peer_heads=4, peer_topk=16)
gc = GroupingConfig(regroup_every=40, stats_candidates=256, stats_tokens_per_circuit=32)
for k, v in over.items():
    setattr(gc, k, type(getattr(gc, k))(v) if getattr(gc, k) is not None else float(v))
D = os.environ.get("COMEDC_DATA", "/home/user/exp/data")
tb, vb = (None, None) if data == "markov" else (f"{D}/{data}_train.bin", f"{D}/{data}_val.bin")
tc = TrainConfig(total_steps=400, batch_size=16, grad_accum=1, seq_len=64, lr=3e-3, warmup_steps=30, seed=seed,
                 log_every=40, eval_every=399, eval_iters=20, ckpt_every=0, train_bin=tb, val_bin=vb,
                 out_dir=f"/tmp/var_{arm}_{data}_{seed}_" + "_".join(f"{k}{v}" for k, v in over.items()))
model, h = train(mc, gc, tc, verbose=False)
s = [x for x in h if "loss" in x]
e = [x for x in h if "val_loss" in x]
ch = [x["membership_churn_rate"] for x in s if "membership_churn_rate" in x]
pc = model.count_params()
nan = not all(math.isfinite(x["loss"]) for x in s) or not all(torch.isfinite(p).all() for p in model.parameters())
last = s[-1]
print(json.dumps({
    "arm": arm, "seed": seed, "data": data, "over": over, "nan": nan,
    "params": pc["total"], "ffn_hidden_per_layer": pc["ffn_hidden_per_layer"],
    "val": round(e[-1]["val_loss"], 4), "swap": round(e[-1].get("swap_penalty", float("nan")), 4),
    "cov": last.get("cell_coverage_frac"), "jac": last.get("circuit_overlap_jaccard"),
    "churn_last": ch[-1] if ch else None, "churn": [round(c, 3) for c in ch],
    **{k: last[k] for k in ("xlayer_cell_set_jaccard", "xlayer_circuit_best_match_jaccard",
                            "unipool_union_coverage", "proto_div", "proto_max_cos", "xround_sat_jaccard",
                            "xround_M_jaccard", "cell_coverage_frac_round_mean") if k in last},
    **({"core_churn_max": max(x["core_churn"] for x in s if "sat_churn_rate" in x),
        "sat_churn": [round(x["sat_churn_rate"], 3) for x in s if "sat_churn_rate" in x]}
       if any("sat_churn_rate" in x for x in s) else {}),
}), flush=True)
