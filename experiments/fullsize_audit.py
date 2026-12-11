"""Full-size parameter counts and FFN multiply-adds per token for every arm (prints JSON)."""
import json
import sys

import torch

from config import ModelConfig, GroupingConfig
from model import CoMEv2

torch.set_num_threads(1)
ARMS = ["dense", "dense_iso", "dyn_coe", "dyn_coe_ucb", "unipool_coe", "dyn_coe_gated", "proto_coe",
        "core_sat_coe", "peer_free"]


def ffn_macs(mc, layers):
    """(nominal, as implemented) FFN + routing multiply-adds per token, summed over the 12 layers."""
    d = mc.d_model
    nom = impl = 0
    for i in range(mc.n_layer):
        if mc.arm == "dense" or (mc.arm == "dense_iso" and mc.dense_iso_scope == "all"):
            w = mc.iso_width() if mc.arm == "dense_iso" else mc.d_ff_dense
            nom += 3 * d * w; impl += 3 * d * w
            continue
        if i not in layers:
            nom += 3 * d * mc.d_ff_dense; impl += 3 * d * mc.d_ff_dense
            continue
        C = mc.n_rounds
        base = 3 * d * C * mc.circuit_size + 3 * d * mc.d_shared
        if mc.arm == "peer_free":
            route = C * (d * mc.peer_heads * mc.peer_key_dim
                         + mc.peer_heads * 2 * int(mc.n_cells ** 0.5) * mc.peer_key_dim // 2)
            nom += base + route; impl += base + route
        elif mc.arm == "dyn_coe_gated":
            mem = mc.member_size()
            route = C * (d * mc.n_circuits + d * mc.gated_key_dim + mem * mc.gated_key_dim)
            nom += base + route
            impl += 3 * d * C * mem + 3 * d * mc.d_shared + route      # masked GEMM computes all 768 rows
        else:
            # proto_coe: S and the STE gate are computed per forward (G*m*r, not per token): no per-token cost
            route = C * d * mc.n_circuits
            nom += base + route; impl += base + route
    return nom, impl


out = {}
dense_macs = None
for layers in ([4, 8], [1, 3, 5, 7, 9, 11]):
    for arm in ARMS:
        mc = ModelConfig(arm=arm, come_layers=list(layers)).apply_arm()
        m = CoMEv2(mc, GroupingConfig(), seed=0)
        pc = m.count_params()
        nom, impl = ffn_macs(mc, layers)
        if arm == "dense":
            dense_macs = nom
        out[f"{arm}{layers}"] = {"total_M": round(pc["total"] / 1e6, 2), "non_emb_M": round(pc["non_embedding"] / 1e6, 2),
                                 "ffn_macs_vs_dense": round(nom / dense_macs, 3),
                                 "ffn_macs_vs_dense_as_implemented": round(impl / dense_macs, 3)}
        del m
print(json.dumps(out, indent=1))
