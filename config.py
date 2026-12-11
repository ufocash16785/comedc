"""CoME v2.0 (Dynamic Overlapping-Circuit CoME) configuration.

Values marked  # SPEC  come straight from the v2.0 spec.
Values marked  # DEFAULT  are left open by the spec; they are our choice and can be changed.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class ModelConfig:
    # ---- backbone (spec 1.1) ----
    vocab_size: int = 50257          # DEFAULT  GPT-2 BPE; matches spec's 123.55M - 84.95M = 38.6M tied embedding
    n_layer: int = 12                # SPEC
    d_model: int = 768               # SPEC
    n_head: int = 12                 # SPEC
    d_ff_dense: int = 2048           # DEFAULT  SwiGLU hidden of non-CoME layers; reproduces spec's 84.95M non-embedding count
    max_seq_len: int = 1024          # DEFAULT  RoPE, so no learned position table (keeps 84.95M exact)
    rope_base: float = 10000.0       # DEFAULT
    norm_eps: float = 1e-6           # DEFAULT  RMSNorm (weight only)
    tie_embeddings: bool = True      # SPEC

    # ---- CoME layers (spec 1.1) ----
    come_layers: List[int] = field(default_factory=lambda: [1, 3, 5, 7, 9, 11])  # SPEC (0-indexed); use [4, 8] for first 4090 throughput test
    n_cells: int = 16384             # SPEC  N
    n_circuits: int = 32             # USER CHOICE (2026-12-11)  G=32 so G*m = N = 16,384 (spec sweep {8, 16, 32}; spec default 16 caps coverage at 50%)
    circuit_size: int = 512          # SPEC  m
    n_rounds: int = 2                # SPEC  C (control: 1)
    k_grp: int = 1                   # SPEC  top-k circuits per round (C=2 -> 1, C=1 -> 2)
    d_shared: int = 256              # SPEC  shared dense SwiGLU expert width
    router_init_std: float = 0.02    # DEFAULT  routers R_t are independent random init (spec 3.1)
    # Circuit gate = G * s_{t,g} when gate_scale_by_g (default), so a circuit's expected weight under a
    # uniform router is 1.0 (same scale as PEER-CoE-Free's k * softmax, and independent of G).
    # gate_scale_by_g=False is the old gate s_{t,g} ~ 1/G, which shrank every circuit output by G (code review).
    gate_scale_by_g: bool = True     # DEFAULT
    circuit_gate_mult: Optional[float] = None   # explicit override of the multiplier (wins over gate_scale_by_g)
    # Circuit dispatch. "loop": one GEMM per circuit (G Python iterations per round).
    # "batched": pad each circuit's tokens to the largest circuit load and run all G circuits as batched
    # GEMMs ([G, max_tok, d] x [G, d, m]); falls back to "loop" when the padding would exceed
    # bmm_max_pad x the real token slots (very unbalanced routing). Both are mathematically identical.
    circuit_dispatch: str = "loop"   # USER CHOICE (2026-12-11 plan): "loop" | "batched"
    bmm_max_pad: float = 4.0         # DEFAULT

    # ---- init (spec 3.1) ----
    # Spec: U, W_gate ~ N(0, 1/sqrt(d)),  V ~ N(0, 1/sqrt(C*k*m*d)).
    # INTERPRETATION: the second argument is read as the STANDARD DEVIATION.
    # Set init_arg_is_variance=True to read it as variance instead (std = arg ** 0.5).
    init_arg_is_variance: bool = False   # DEFAULT
    init_std: float = 0.02           # DEFAULT  non-CoME weights (attn, dense FFN, shared expert, embedding)

    # ---- arm switches (spec 4 control matrix) ----
    # "dyn_coe"   : DynCircuit-CoE (main)  C=2, top-1 per round, overlapping, regrouped
    # "dyn_flat"  : DynCircuit-Flat        C=1, top-2, overlapping, regrouped
    # "coe_fixed" : CoE-Coarse-Fixed       C=2, top-1, disjoint, never regrouped
    # "dense"     : Std-Transformer        all layers dense FFN (d_ff_dense = 2048, backbone reference)
    # "dense_iso" : Std-Transformer, Iso-Active-Compute: dense SwiGLU of width C*k*m + d_shared = 1280
    #               (= active width of one CoME layer). dense_iso_scope="all": all 12 layers 1280 (default);
    #               "come_layers": only the come_layers 1280, the other layers 2048
    # Variants (2026-12-11 plan, Step 3); all C=2, top-1 circuit per round, 1024 active cells per layer:
    # "dyn_coe_ucb"   : dyn_coe + UCB exploration bonus for idle cells at regroup (GroupingConfig.ucb_*)
    # "unipool_coe"   : one cell pool (unipool_n_cells) shared by all come_layers; each layer keeps its own
    #                   M, A, routers and shared expert
    # "dyn_coe_gated" : circuits hold gated_member_size (768) cells; a light per-token gate keeps the top
    #                   circuit_size (512) of them -> same 512 active cells per round
    # Higher-order grouping variants (2026-12-11 plan 2):
    # "proto_coe"     : membership M = top-m of a learnable prototype-cell affinity S = cos(P_g, K_i) / proto_temp
    #                   (instead of the gradient-free EMA |h| statistics); a straight-through gate (forward value
    #                   exactly 1) sends the LM gradient into P_proto and K_cell
    # "core_sat_coe"  : each circuit = core_frac * m fixed core cells (never regrouped) + satellite cells that
    #                   are regrouped; separate M, A, A_obs per round t ([C, G, m], [C, G, N])
    # "peer_free" : PEER-CoE-Free          C=2, each token freely picks K_t=512 single cells per round
    #                                      (PEER product-key retrieval, no circuits, no regrouping)
    arm: str = "dyn_coe"

    # ---- PEER-CoE-Free control (spec 4: "free pick of K_t = 512 single cells, no circuit grouping") ----
    # K_t = peer_heads * peer_topk must equal k_grp * circuit_size (Iso-Active-Compute: 512 cells / round).
    peer_heads: int = 8              # DEFAULT  retrieval heads (PEER multi-head); heads share the product keys
    peer_topk: int = 64              # DEFAULT  cells per head per round -> 8 * 64 = 512 = K_t (SPEC)
    peer_key_dim: int = 32           # DEFAULT  query/key width per head, split into two halves of 16 (product keys)
    peer_key_init_std: Optional[float] = None   # DEFAULT  None -> 1/sqrt(peer_key_dim/2); queries use router_init_std
    # Cell weights = peer_gate_scale * peer_topk * softmax(top-k scores) per head (fp32) -> mean weight 1 per cell.
    peer_gate_scale: float = 1.0     # DEFAULT
    peer_token_chunk: int = 512      # DEFAULT  tokens per gather chunk (recomputed in backward to bound memory)
    d_ff_iso: Optional[int] = None   # dense_iso width; None -> n_rounds * k_grp * circuit_size + d_shared
    dense_iso_scope: str = "all"     # DEFAULT  "all" | "come_layers"
    # ---- variants ----
    unipool_n_cells: int = 32768     # USER PLAN  shared pool size for unipool_coe (32768 or 16384)
    gated_member_size: Optional[int] = None   # dyn_coe_gated circuit capacity; None -> 1.5 * circuit_size (768)
    gated_key_dim: int = 32          # DEFAULT  gate = (x Q) . k_i, Q in R^{d x r}, one key k_i in R^r per cell
    # proto_coe
    proto_dim: int = 32              # USER PLAN  width of prototypes P_proto [G, r] and cell keys K_cell [N, r]
    proto_temp: float = 0.1          # USER PLAN  S = cos(P_g, K_i) / proto_temp
    proto_div_coef: float = 0.01     # USER PLAN  added to lb_loss: coef * ||norm(P) norm(P)^T - I||_F^2 / G

    def member_size(self):
        """Cells per circuit in M (= circuit_size except for dyn_coe_gated)."""
        if self.arm == "dyn_coe_gated":
            return self.gated_member_size or (self.circuit_size * 3) // 2
        return self.circuit_size

    def iso_width(self):
        return self.d_ff_iso or (self.n_rounds * self.k_grp * self.circuit_size + self.d_shared)

    def apply_arm(self):
        if self.arm == "dyn_flat":
            self.n_rounds, self.k_grp = 1, 2
        elif self.arm in ("dyn_coe", "coe_fixed", "dyn_coe_ucb", "unipool_coe", "dyn_coe_gated",
                          "proto_coe", "core_sat_coe"):
            self.n_rounds, self.k_grp = 2, 1
        elif self.arm == "peer_free":
            self.n_rounds, self.k_grp = 2, 1
            assert self.peer_heads * self.peer_topk == self.k_grp * self.circuit_size, \
                "PEER-CoE-Free must pick the same number of cells per round as one circuit (Iso-Active-Compute)"
        elif self.arm == "dense":
            self.come_layers = []
        elif self.arm == "dense_iso":
            self.n_rounds, self.k_grp = 2, 1     # only used to size the iso-compute dense FFN
        else:
            raise ValueError(self.arm)
        return self


@dataclass
class GroupingConfig:
    regroup_every: int = 200         # SPEC  T
    phase_a_frac: float = 0.7        # SPEC  regroup during first 70% of steps, freeze M afterwards
    max_overlap: int = 4             # SPEC  r_max (example value in spec)
    # Soft diversity cap: a cell already in >= r_max circuits has its affinity reduced by
    # overlap_penalty * (excess + 1) * (score scale). inf = hard cap.
    overlap_penalty: float = float("inf")   # DEFAULT
    # Coverage pressure (NOT in the spec): every membership a cell already holds lowers its score by
    # share_penalty * (mean affinity). Raises cell_coverage_frac at the cost of overlap. 0 = spec behaviour.
    share_penalty: float = 1.0       # USER CHOICE (2026-12-11), see smoke_results/coverage_sweep.md
    # Optional decay of share_penalty over Phase A (progress p = step / Phase-B start):
    #   "constant": share_penalty;  "linear": final + (start - final) * (1 - p);
    #   "cosine": final + (start - final) * 0.5 * (1 + cos(pi * p)).
    # Review suggestion if churn does not settle on long runs: share_penalty 0.3-0.5, or a decay to 0.
    share_penalty_schedule: str = "constant"   # DEFAULT
    share_penalty_final: float = 0.0           # DEFAULT  end value for linear / cosine
    assign_chunk: int = 64           # DEFAULT  round-robin chunk when circuits take turns picking cells (fairness)
    ema_decay: float = 0.99          # DEFAULT  EMA of co-activation matrix A[G, N]
    stats_every: int = 1             # DEFAULT  collect co-activation stats every k steps
    stats_candidates: int = 1024     # DEFAULT  random non-member candidate cells scored per layer per stats step
    stats_tokens_per_circuit: int = 64   # DEFAULT  token subsample per circuit for candidate scoring
    init_disjoint: bool = True       # DEFAULT  initial M: disjoint random slices of a random permutation
    #   (when G*m > N, consecutive wrapped slices: each cell in floor or ceil of G*m/N circuits)
    # dyn_coe_ucb: score += ucb_explore_coef * sqrt(log(regroup_count + 2) * idle) * scale, where idle counts
    # the regroups a cell has spent outside every circuit (0 right after it is picked).
    ucb_explore_coef: float = 0.5    # USER PLAN
    ucb_share_penalty: Optional[float] = 0.3   # USER PLAN  share_penalty used by dyn_coe_ucb (None -> share_penalty)
    # core_sat_coe: the first round(core_frac * m) columns of every circuit are core cells (disjoint across
    # circuits, never regrouped); the rest are satellite cells, regrouped per round from A[t]. max_overlap and
    # share_penalty count satellite memberships only.
    core_frac: float = 0.5           # USER PLAN


@dataclass
class TrainConfig:
    total_steps: int = 30518         # DEFAULT  1B tokens / (batch 32 * seq 1024)
    batch_size: int = 8              # DEFAULT  micro-batch (4090)
    grad_accum: int = 4              # DEFAULT  -> 32 seqs * 1024 = 32,768 tokens/step
    seq_len: int = 1024              # DEFAULT
    lr: float = 3e-4                 # SPEC v1.0 3.1 (AdamW lr 3e-4, cosine, clip 1.0 for every arm; v2 inherits it)
    min_lr_frac: float = 0.1         # DEFAULT  cosine floor
    warmup_steps: int = 1000         # DEFAULT
    weight_decay: float = 0.1        # DEFAULT
    betas: tuple = (0.9, 0.95)       # DEFAULT
    grad_clip: float = 1.0           # DEFAULT
    lb_coef: float = 0.01            # SPEC  beta_lb, active from step 1
    dtype: str = "bfloat16"          # DEFAULT  autocast dtype on GPU (router softmax always fp32)
    log_every: int = 10
    eval_every: int = 500
    eval_iters: int = 50
    ckpt_every: int = 2000
    out_dir: str = "runs/come_v2"
    train_bin: Optional[str] = None  # uint16 token file (nanoGPT-style). None -> synthetic data
    val_bin: Optional[str] = None
    seed: int = 1337
    compile: bool = False


def to_dict(*cfgs):
    out = {}
    for c in cfgs:
        out[type(c).__name__] = asdict(c)
    return out
