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
    # "dense"     : Std-Transformer        all layers dense FFN
    # (PEER-CoE-Free is not implemented here.)
    arm: str = "dyn_coe"

    def apply_arm(self):
        if self.arm == "dyn_flat":
            self.n_rounds, self.k_grp = 1, 2
        elif self.arm in ("dyn_coe", "coe_fixed"):
            self.n_rounds, self.k_grp = 2, 1
        elif self.arm == "dense":
            self.come_layers = []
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
    assign_chunk: int = 64           # DEFAULT  round-robin chunk when circuits take turns picking cells (fairness)
    ema_decay: float = 0.99          # DEFAULT  EMA of co-activation matrix A[G, N]
    stats_every: int = 1             # DEFAULT  collect co-activation stats every k steps
    stats_candidates: int = 1024     # DEFAULT  random non-member candidate cells scored per layer per stats step
    stats_tokens_per_circuit: int = 64   # DEFAULT  token subsample per circuit for candidate scoring
    init_disjoint: bool = True       # DEFAULT  initial M: disjoint random slices of a random permutation


@dataclass
class TrainConfig:
    total_steps: int = 30518         # DEFAULT  1B tokens / (batch 32 * seq 1024)
    batch_size: int = 8              # DEFAULT  micro-batch (4090)
    grad_accum: int = 4              # DEFAULT  -> 32 seqs * 1024 = 32,768 tokens/step
    seq_len: int = 1024              # DEFAULT
    lr: float = 6e-4                 # DEFAULT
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
