import sys, json, torch
from config import *; from train import train
torch.set_num_threads(1)
data, seed, sp = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
mc = ModelConfig(arm="dyn_coe", vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256,
                 max_seq_len=128, come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64, d_shared=32)
gc = GroupingConfig(regroup_every=40, stats_candidates=256, stats_tokens_per_circuit=32, share_penalty=sp)
D = "/home/user/exp/data"
tb, vb = (None, None) if data == "markov" else (f"{D}/{data}_train.bin", f"{D}/{data}_val.bin")
tc = TrainConfig(total_steps=400, batch_size=16, grad_accum=1, seq_len=64, lr=3e-3, warmup_steps=30, seed=seed,
                 log_every=40, eval_every=399, eval_iters=20, ckpt_every=0, train_bin=tb, val_bin=vb,
                 out_dir=f"/tmp/sw_{data}_{seed}_{sp}")
_, h = train(mc, gc, tc, verbose=False)
s = [x for x in h if "loss" in x]; e = [x for x in h if "val_loss" in x]; ch = [x["membership_churn_rate"] for x in s if "membership_churn_rate" in x]
print(json.dumps({"data": data, "seed": seed, "sp": sp, "val": round(e[-1]["val_loss"], 4),
    "cov": round(s[-1]["cell_coverage_frac"], 4), "cov_traj": [round(x["cell_coverage_frac"], 3) for x in s],
    "jac": round(s[-1]["circuit_overlap_jaccard"], 4), "churn": [round(c, 3) for c in ch]}), flush=True)
