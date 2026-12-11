"""CoME v2.0 — Dynamic Overlapping-Circuit CoME (from-scratch pretraining).

Spec sections implemented here:
  1.1  12-layer Pre-Norm decoder, d=768, 12 heads, tied embeddings; CoME on chosen layers.
  1.2  Cell pool (U, W_gate, V in R^{N x d}, d_cell = 1), overlapping membership table M [G, m],
       group-level gather, C rounds of independent circuit routers (fp32 softmax, top-k),
       inner residual  x^(t) = x^(t-1) + 1/sqrt(C) * sum_g s_{t,g} Circuit_g(x^(t-1)),
       output y = x^(C) + E_shared(x^(0)).
  2.1  EMA co-activation A [G, N] (members from the forward pass, plus random candidate cells),
       overlapping top-m regrouping with a max-overlap cap r_max.
  3.1  Init: U, W_gate ~ N(0, 1/sqrt(d)), V ~ N(0, 1/sqrt(C*k*m*d)); routers independent.
  3.2  Per-round load-balance loss; structural metrics (Jaccard overlap, coverage, churn).
  4    PEER-CoE-Free control (PeerFreeFFN): same cell pool and relay, but each token freely picks
       K_t = 512 single cells per round by PEER product-key retrieval (no circuits, no regrouping).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig, GroupingConfig


# --------------------------------------------------------------------------- backbone
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).type_as(x)


def rope_cache(seq_len, head_dim, base, device):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: [B, H, T, hd]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.hd = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.proj.is_residual_out = True

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)
        self.w_down.is_residual_out = True

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# --------------------------------------------------------------------------- CoME layer
class DynamicCircuitFFN(nn.Module):
    """Overlapping-circuit cell pool with C-round CoE relay. Replaces the FFN of one block."""

    def __init__(self, cfg: ModelConfig, gcfg: GroupingConfig, pool=None):
        super().__init__()
        N = pool.N if pool is not None else cfg.n_cells
        d, G, C, k = cfg.d_model, cfg.n_circuits, cfg.n_rounds, cfg.k_grp
        m = cfg.member_size()                     # cells per circuit in M
        self.m_active = cfg.circuit_size          # cells per selected circuit that compute (512)
        assert m <= N and k <= G and self.m_active <= m
        assert G * m <= N * gcfg.max_overlap, "G*m slots cannot fit under the overlap cap r_max"
        self.N, self.d, self.G, self.m, self.C, self.k = N, d, G, m, C, k
        self.gcfg = gcfg
        self.gated = cfg.arm == "dyn_coe_gated"
        self.ucb = cfg.arm == "dyn_coe_ucb"
        self.proto = cfg.arm == "proto_coe"
        self.core_sat = cfg.arm == "core_sat_coe"
        if self.core_sat:
            self.m_core = int(round(gcfg.core_frac * m))      # fixed core columns of every circuit
            assert 0 <= self.m_core < m and G * self.m_core <= N, "core cells are disjoint across circuits"
            self.last_core_churn = 0.0

        # cell pool: row i of U / W_gate / V is cell i  (d_cell = 1)
        if pool is None:
            self.U = nn.Parameter(torch.empty(N, d))
            self.W_gate = nn.Parameter(torch.empty(N, d))
            self.V = nn.Parameter(torch.empty(N, d))
            for p in (self.U, self.W_gate, self.V):
                p.is_cell_pool = True
        self._pool = [pool]          # plain list: the shared pool is registered once, on the model
        if self.gated:
            r = cfg.gated_key_dim
            self.gate_query = nn.Parameter(torch.empty(d, r))
            self.cell_keys = nn.Parameter(torch.empty(N, r))
            for p in (self.gate_query, self.cell_keys):
                p.is_router = True
            self.cell_keys.no_weight_decay = True    # idle cells get no gradient; do not shrink their keys
        if self.proto:
            # learnable prototype-cell affinity S = cos(P_g, K_i) / proto_temp  [G, N]
            self.P_proto = nn.Parameter(torch.empty(G, cfg.proto_dim))
            self.K_cell = nn.Parameter(torch.empty(N, cfg.proto_dim))
            for p in (self.P_proto, self.K_cell):
                p.is_router = True
                p.no_weight_decay = True     # only the direction matters (cosine); non-members get no gradient
        if self.ucb:
            self.register_buffer("idle", torch.zeros(N))                  # regroups spent outside every circuit
            self.register_buffer("regroup_count", torch.zeros((), dtype=torch.long))
        # C independent circuit routers R_t in R^{d x G}
        self.routers = nn.ParameterList([nn.Parameter(torch.empty(d, G)) for _ in range(C)])
        for r in self.routers:
            r.is_router = True
        self.shared = SwiGLU(d, cfg.d_shared)   # shared dense expert E_hat

        # slow-timescale state (buffers -> saved in checkpoints, no gradient)
        # core_sat_coe keeps one table per round: M [C, G, m], A / A_obs [C, G, N]
        R = C if self.core_sat else 1
        lead = (C,) if self.core_sat else ()
        self.register_buffer("M", torch.zeros(*lead, G, m, dtype=torch.long))
        self.register_buffer("A", torch.zeros(*lead, G, N))          # EMA co-activation (biased)
        self.register_buffer("A_obs", torch.zeros(*lead, G, N))      # #EMA updates per entry (bias correction)
        self.register_buffer("_stat_sum", torch.zeros(R * G * N), persistent=False)
        self.register_buffer("_stat_cnt", torch.zeros(R * G * N), persistent=False)
        self.register_buffer("_usage", torch.zeros(C, G), persistent=False)        # token counts per round
        self.register_buffer("_joint", torch.zeros(G, G), persistent=False)        # round1 x round2 top-1 co-use

        self.collect_stats = False   # turned on by the trainer on stats steps
        self.swap_rounds = False     # eval-only ablation: apply routers in reverse order (spec 4, gate 2)
        self.record_routing = False  # continual.py: keep this forward's input and routing
        self.last_routing, self.last_input = [], None
        self.cfg = cfg
        if cfg.circuit_gate_mult is not None:
            self.gate_mult = float(cfg.circuit_gate_mult)
        else:
            self.gate_mult = float(G) if cfg.gate_scale_by_g else 1.0
        self.last_impl = None        # "batched" or "loop": what the last forward used

    def _cell(self, name):
        p = self._parameters.get(name)
        return p if p is not None else getattr(self._pool[0], name)

    U = property(lambda self: self._cell("U"))
    W_gate = property(lambda self: self._cell("W_gate"))
    V = property(lambda self: self._cell("V"))

    # ---- init (spec 3.1) ----
    @staticmethod
    def cell_init_std(cfg):
        """(std of U and W_gate, std of V). V uses the ACTIVE cells per round (m_active = circuit_size)."""
        a_uw = 1.0 / math.sqrt(cfg.d_model)
        a_v = 1.0 / math.sqrt(cfg.n_rounds * cfg.k_grp * cfg.circuit_size * cfg.d_model)
        if cfg.init_arg_is_variance:
            a_uw, a_v = math.sqrt(a_uw), math.sqrt(a_v)
        return a_uw, a_v

    @torch.no_grad()
    def reset_parameters(self, generator=None):
        cfg = self.cfg
        if self._pool[0] is None:                        # a shared pool is initialised once by the model
            a_uw, a_v = self.cell_init_std(cfg)
            self.U.normal_(0.0, a_uw, generator=generator)
            self.W_gate.normal_(0.0, a_uw, generator=generator)
            self.V.normal_(0.0, a_v, generator=generator)   # NOT zero: no double-zero deadlock
        for r in self.routers:                           # independent random init per round
            r.normal_(0.0, cfg.router_init_std, generator=generator)
        if self.gated:
            self.gate_query.normal_(0.0, cfg.router_init_std, generator=generator)
            self.cell_keys.normal_(0.0, 1.0 / math.sqrt(cfg.gated_key_dim), generator=generator)
        if self.ucb:
            self.idle.zero_(); self.regroup_count.zero_()
        if self.proto:
            self.P_proto.normal_(0.0, 1.0, generator=generator)
            self.K_cell.normal_(0.0, 1.0, generator=generator)
            # initial M = the same overlapping top-m assignment as a regroup, on S at init
            score = self.proto_affinity()
            taken = self._assign(score, self.m, self.share_penalty_at(0.0), generator,
                                 score.clamp_min(0).mean().clamp_min(1e-8))
            self.M.copy_(torch.stack([taken[g].nonzero().squeeze(1) for g in range(self.G)]))
        elif self.core_sat:
            # core: disjoint slices of a random permutation (one fixed anchor set per circuit, shared by the
            # rounds); satellites: disjoint slices of the remaining cells, the same start table for every round
            # (the rounds then diverge through their own A[t] at each regroup)
            G, mc, ms = self.G, self.m_core, self.m - self.m_core
            perm = torch.randperm(self.N, generator=generator)
            core = perm[: G * mc].view(G, mc).sort(dim=1).values
            rest = perm[G * mc:]
            assert rest.numel() >= ms
            sat = rest[torch.arange(G * ms) % rest.numel()].view(G, ms).sort(dim=1).values
            self.M.copy_(torch.cat([core, sat], 1)[None].expand(self.C, G, self.m))
            self.last_core_churn = 0.0
        elif self.gcfg.init_disjoint:
            perm = torch.randperm(self.N, generator=generator)
            idx = (torch.arange(self.G * self.m) % self.N).view(self.G, self.m)   # wraps when G*m > N
            self.M.copy_(perm[idx].sort(dim=1).values)
        else:
            self.M.copy_(torch.stack([torch.randperm(self.N, generator=generator)[: self.m]
                                      for _ in range(self.G)]).sort(dim=1).values)
        self.A.zero_(); self.A_obs.zero_()

    # ---- forward ----
    def forward(self, x0):
        """x0: [B, T, d] (already RMS-normed block input). Returns (delta, lb_loss)."""
        B, T, d = x0.shape
        x0f = x0.reshape(-1, d)
        n = x0f.shape[0]
        G, m, C, k = self.G, self.m, self.C, self.k

        # group-level gather: G*m rows per table, independent of batch / seq length
        tables = []
        for Mt in (self.M if self.core_sat else self.M[None]):
            Mf = Mt.reshape(-1)
            tables.append((self.U[Mf].view(G, m, d), self.W_gate[Mf].view(G, m, d), self.V[Mf].view(G, m, d)))

        ste = self._proto_ste() if self.proto else None      # [G, m], forward value exactly 1.0
        x = x0f
        lb_total = x0f.new_zeros((), dtype=torch.float32)
        order = list(range(C))[::-1] if self.swap_rounds else list(range(C))
        if self.record_routing:
            self.last_routing = []           # [n, k] circuit ids per round (continual.py)
            self.last_input = x0f.detach()
        top1_per_round = []
        for t in order:
            R = self.routers[t]
            with torch.autocast(device_type=x.device.type, enabled=False):
                probs = torch.softmax(x.float() @ R.float(), dim=-1)      # [n, G] fp32
            topv, topi = probs.topk(k, dim=-1)                              # [n, k]
            top1_per_round.append(topi[:, 0])
            if self.record_routing:
                self.last_routing.append(topi.detach())

            # load-balance loss for this round (Switch-style): G * sum_g f_g * P_g
            counts = torch.bincount(topi.reshape(-1), minlength=G).float()
            f = counts / (n * k)
            P = probs.mean(0)
            lb_total = lb_total + G * (f.detach() * P).sum()
            if self.training:
                self._usage[t] += counts.detach()

            # dispatch: sort (token, slot) pairs by circuit
            flat_c = topi.reshape(-1)
            flat_tok = torch.arange(n, device=x.device).repeat_interleave(k)
            flat_w = topv.reshape(-1) * self.gate_mult     # G * s_{t,g}: expected weight 1 per circuit
            sort_idx = torch.argsort(flat_c, stable=True)
            r = t if self.core_sat else 0                   # round t uses its own table (core_sat_coe)
            Ug, Wg, Vg = tables[r]
            delta = self._run_circuits(x, flat_tok[sort_idx], flat_w[sort_idx], flat_c[sort_idx],
                                       counts.long(), Wg, Ug, Vg, self.round_members(t), r * G * self.N, ste)
            x = x + delta / math.sqrt(C)

        if self.training and C >= 2 and k == 1 and not self.swap_rounds:
            j = top1_per_round[0] * G + top1_per_round[1]
            self._joint += torch.bincount(j, minlength=G * G).view(G, G).float()

        y_minus_x0 = (x - x0f) + self.shared(x0f)   # y - x^(0); the block adds this to the residual
        lb = lb_total / C
        if self.proto:
            lb = lb + self.cfg.proto_div_coef * self.proto_div()
        return y_minus_x0.view(B, T, d), lb

    def _run_circuits(self, x, tok_sorted, w_sorted, circ_sorted, counts, Wg, Ug, Vg, Mt, off, ste=None):
        """sum over selected circuits of w * Circuit_g(x), scattered back to tokens. [n, d]
        Mt: membership table used this round [G, m]; off: offset of this round's block in the statistics
        buffers; ste: proto_coe straight-through gate [G, m] (value 1.0)."""
        G, d = self.G, self.d
        n_slots = tok_sorted.numel()
        cap = int(counts.max()) if n_slots else 0
        stats = self.collect_stats and self.training and not self.proto   # proto_coe regroups from S, not A
        delta = torch.zeros_like(x)
        if self.cfg.circuit_dispatch == "batched" and 0 < cap * G <= self.cfg.bmm_max_pad * n_slots:
            self.last_impl = "batched"
            starts = counts.cumsum(0) - counts
            rank = torch.arange(n_slots, device=x.device) - starts[circ_sorted]      # slot inside its circuit
            Xp = x.new_zeros(G, cap, d).index_put((circ_sorted, rank), x[tok_sorted])   # [G, cap, d], zero-padded
            h = F.silu(torch.bmm(Xp, Wg.transpose(1, 2))) * torch.bmm(Xp, Ug.transpose(1, 2))   # [G, cap, m]
            if self.gated:
                hg = h * self._cell_gate(Xp, self.cell_keys[Mt])
            elif ste is not None:
                hg = h * ste[:, None, :].to(h.dtype)
            else:
                hg = h
            out = torch.bmm(hg, Vg)[circ_sorted, rank]                                # [n_slots, d]
            delta.index_add_(0, tok_sorted, (out * w_sorted[:, None].to(out.dtype)).to(delta.dtype))
            if stats:
                self._collect_batched(Xp.detach(), h.detach(), counts, Mt, off)
            return delta
        self.last_impl = "loop"
        bounds = counts.cumsum(0).tolist()
        start = 0
        for g in range(G):
            end = bounds[g]
            if end == start:
                continue
            toks = tok_sorted[start:end]
            xs = x[toks]                                                # [n_g, d]
            h = F.silu(xs @ Wg[g].t()) * (xs @ Ug[g].t())               # [n_g, m]
            if self.gated:
                hg = h * self._cell_gate(xs, self.cell_keys[Mt[g]])
            elif ste is not None:
                hg = h * ste[g].to(h.dtype)
            else:
                hg = h
            out = hg @ Vg[g]                                            # [n_g, d]
            delta.index_add_(0, toks, (out * w_sorted[start:end, None].to(out.dtype)).to(delta.dtype))
            if stats:
                self._collect(g, xs.detach(), h.detach(), Mt, off)
            start = end
        return delta

    def _cell_gate(self, xs, keys):
        """dyn_coe_gated: per-token weights over the circuit's m member cells. Only the top m_active cells
        get a non-zero weight m_active * softmax(score) (fp32, mean 1 like PEER); the others get 0.
        xs [..., n, d], keys [..., m, r] -> [..., n, m]."""
        with torch.autocast(device_type=xs.device.type, enabled=False):
            score = (xs.float() @ self.gate_query.float()) @ keys.float().transpose(-1, -2)
            top = score.topk(self.m_active, dim=-1)
            w = torch.zeros_like(score).scatter(-1, top.indices, torch.softmax(top.values, -1) * self.m_active)
        return w.to(xs.dtype)

    def round_members(self, t):
        """Membership table [G, m] used by round t."""
        return self.M[t] if self.core_sat else self.M

    def core_cells(self):
        """core_sat_coe: the cells that are core in any circuit (empty for other arms)."""
        if not self.core_sat:
            return self.M.new_zeros(0)
        return torch.unique(self.M[0, :, : self.m_core])

    # ---- proto_coe: differentiable prototype grouping ----
    def proto_affinity(self, cells=None):
        """S = cos(P_g, K_i) / proto_temp in fp32. cells None -> [G, N]; cells [G, m] -> S[g, cells[g]] [G, m]."""
        with torch.autocast(device_type=self.P_proto.device.type, enabled=False):
            Pn = F.normalize(self.P_proto.float(), dim=-1)
            if cells is None:
                return Pn @ F.normalize(self.K_cell.float(), dim=-1).t() / self.cfg.proto_temp
            Kn = F.normalize(self.K_cell[cells].float(), dim=-1)                 # [G, m, r]
            return (Kn @ Pn[:, :, None]).squeeze(-1) / self.cfg.proto_temp

    def _proto_ste(self):
        """Straight-through gate on the members' hidden units. The plan's (1 - sig).detach() + sig equals 1 only
        up to rounding; 1 + (sig - sig.detach()) has the same gradient d sig / dS and is exactly 1.0 forward
        (x - x == 0 exactly), so outputs, scale and the batched / loop equivalence are untouched."""
        sig = torch.sigmoid(self.proto_affinity(self.M))
        return 1.0 + (sig - sig.detach())

    def proto_div(self):
        """||norm(P) norm(P)^T - I||_F^2 / G: 0 when the G prototypes are orthogonal (needs proto_dim >= G)."""
        with torch.autocast(device_type=self.P_proto.device.type, enabled=False):
            Pn = F.normalize(self.P_proto.float(), dim=-1)
            gram = Pn @ Pn.t()
            return (gram - torch.eye(self.G, device=gram.device)).square().sum() / self.G

    @torch.no_grad()
    def _collect_batched(self, Xp, h, counts, Mt, off=0):
        """Same statistics as _collect, for all circuits at once (padded rows are zero and excluded)."""
        G, N = self.G, self.N
        dev = Xp.device
        valid = counts > 0
        gi = torch.arange(G, device=dev)[:, None]
        a_mem = h.float().abs().sum(1) / counts.clamp_min(1)[:, None].float()     # [G, m]
        idx = (off + gi * N + Mt)[valid].reshape(-1)
        self._stat_sum.index_add_(0, idx, a_mem[valid].reshape(-1))
        self._stat_cnt.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        nc, S = self.gcfg.stats_candidates, self.gcfg.stats_tokens_per_circuit
        if nc <= 0:
            return
        r = (torch.rand(G, S, device=dev) * counts[:, None].float()).long()      # random real rows per circuit
        Xs = Xp[gi, r]                                                            # [G, S, d]
        cand = torch.randint(0, N, (nc,), device=dev)
        hc = F.silu(Xs @ self.W_gate[cand].t().to(Xs.dtype)) * (Xs @ self.U[cand].t().to(Xs.dtype))   # [G, S, nc]
        a_c = hc.float().abs().mean(1)                                            # [G, nc]
        idx = (off + gi * N + cand[None])[valid].reshape(-1)
        self._stat_sum.index_add_(0, idx, a_c[valid].reshape(-1))
        self._stat_cnt.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))

    # ---- co-activation statistics (spec 2.1 step 1, no grad) ----
    @torch.no_grad()
    def _collect(self, g, xs, h, Mt, off=0):
        N = self.N
        # members: activation strength a_i = |SiLU(x.w_gate_i) * (x.u_i)| is already in h
        a_mem = h.float().abs().mean(0)                                     # [m]
        idx = off + g * N + Mt[g]
        self._stat_sum.index_add_(0, idx, a_mem)
        self._stat_cnt.index_add_(0, idx, torch.ones_like(a_mem))
        # random candidate cells (so non-members can earn their way into circuit g)
        nc = self.gcfg.stats_candidates
        if nc <= 0:
            return
        S = self.gcfg.stats_tokens_per_circuit
        if xs.shape[0] > S:
            xs = xs[torch.randint(0, xs.shape[0], (S,), device=xs.device)]
        cand = torch.randint(0, N, (nc,), device=xs.device)
        hc = F.silu(xs @ self.W_gate[cand].t().to(xs.dtype)) * (xs @ self.U[cand].t().to(xs.dtype))
        a_c = hc.float().abs().mean(0)
        idx = off + g * N + cand
        self._stat_sum.index_add_(0, idx, a_c)
        self._stat_cnt.index_add_(0, idx, torch.ones_like(a_c))

    @torch.no_grad()
    def commit_stats(self):
        """Fold this step's accumulated activations into the EMA matrix A (call once per optimizer step)."""
        cnt = self._stat_cnt.view_as(self.A)
        seen = cnt > 0
        if seen.any():
            mean = self._stat_sum.view_as(self.A) / cnt.clamp_min(1)
            dcy = self.gcfg.ema_decay
            self.A[seen] = dcy * self.A[seen] + (1 - dcy) * mean[seen]
            self.A_obs[seen] += 1
        self._stat_sum.zero_(); self._stat_cnt.zero_()

    def affinity(self):
        """Bias-corrected EMA; never-observed entries get -1 (below any real |activation| >= 0)."""
        corr = 1 - self.gcfg.ema_decay ** self.A_obs
        return torch.where(self.A_obs > 0, self.A / corr.clamp_min(1e-12), torch.full_like(self.A, -1.0))

    # ---- overlapping top-m regrouping (spec 2.1 step 2) ----
    @torch.no_grad()
    def share_penalty_at(self, progress):
        g = self.gcfg
        p = min(max(progress, 0.0), 1.0)
        if g.share_penalty_schedule == "constant":
            return g.share_penalty
        if g.share_penalty_schedule == "linear":
            return g.share_penalty_final + (g.share_penalty - g.share_penalty_final) * (1 - p)
        if g.share_penalty_schedule == "cosine":
            return g.share_penalty_final + (g.share_penalty - g.share_penalty_final) * 0.5 * (1 + math.cos(math.pi * p))
        raise ValueError(g.share_penalty_schedule)

    @torch.no_grad()
    def _assign(self, score, n_pick, sp, generator, scale, blocked=None):
        """Overlapping round-robin top-n_pick per circuit on score [G, N]. Circuits take turns (random order each
        round) picking `assign_chunk` cells, so no circuit can grab all the hot cells before the caps kick in.
        max_overlap / share_penalty count only the memberships picked here; blocked [G, N] cells are never picked.
        Returns the bool mask [G, N] of picked cells."""
        G, N = score.shape
        rmax, pen, chunk = self.gcfg.max_overlap, self.gcfg.overlap_penalty, self.gcfg.assign_chunk
        counts = torch.zeros(N, device=score.device)
        taken = torch.zeros(G, N, dtype=torch.bool, device=score.device)
        filled = [0] * G
        while min(filled) < n_pick:
            order = torch.randperm(G, generator=generator).tolist()
            for g in order:
                need = min(chunk, n_pick - filled[g])
                if need == 0:
                    continue
                s = score[g].clone()
                excess = (counts - rmax + 1).clamp_min(0)
                if math.isinf(pen):
                    s[excess > 0] = -float("inf")
                else:
                    s = s - pen * excess * scale
                if sp > 0:
                    s = s - sp * counts * scale
                s[taken[g]] = -float("inf")
                if blocked is not None:
                    s[blocked[g]] = -float("inf")
                pick = s.topk(need).indices
                taken[g, pick] = True
                counts[pick] += 1
                filled[g] += need
        return taken

    @torch.no_grad()
    def regroup(self, generator=None, progress=0.0):
        G, m, N = self.G, self.m, self.N
        sp = self.share_penalty_at(progress)
        if self.ucb and self.gcfg.ucb_share_penalty is not None:
            sp = self.gcfg.ucb_share_penalty
        if self.core_sat:
            return self._regroup_core_sat(generator, sp)
        score = self.proto_affinity() if self.proto else self.affinity()
        scale = score.clamp_min(0).mean().clamp_min(1e-8)
        if self.ucb:      # exploration bonus for cells that sat outside every circuit
            bonus = self.gcfg.ucb_explore_coef * torch.sqrt(
                math.log(float(self.regroup_count) + 2) * self.idle) * scale
            score = score + bonus[None, :]
        taken = self._assign(score, m, sp, generator, scale)
        new_M = torch.stack([taken[g].nonzero().squeeze(1) for g in range(G)])   # sorted indices
        old_M = self.M.clone()
        churn = self._churn(old_M, new_M)
        self.M.copy_(new_M)
        out = {"membership_churn_rate": churn, "share_penalty": sp}
        if self.ucb:
            member = taken.any(0)
            self.idle.add_(1).masked_fill_(member, 0)
            self.regroup_count += 1
            out["ucb_idle_cells"] = int((~member).sum())
        return out

    @torch.no_grad()
    def _regroup_core_sat(self, generator, sp):
        """Core columns stay; each round t refills its satellite columns from A[t] (never its own core cells).
        max_overlap and share_penalty count satellite memberships of that round only."""
        G, N, mc = self.G, self.N, self.m_core
        ms = self.m - mc
        aff = self.affinity()                                   # [C, G, N]
        core = self.M[0, :, :mc]
        blocked = torch.zeros(G, N, dtype=torch.bool, device=core.device).scatter_(1, core, True)
        old_M = self.M.clone()
        new_M = torch.empty_like(self.M)
        sat_churn = []
        for t in range(self.C):
            score = aff[t]
            taken = self._assign(score, ms, sp, generator, score.clamp_min(0).mean().clamp_min(1e-8), blocked)
            sat = torch.stack([taken[g].nonzero().squeeze(1) for g in range(G)])
            new_M[t] = torch.cat([core, sat], 1)
            old_sat = torch.zeros(G, N, dtype=torch.bool, device=core.device).scatter_(1, old_M[t, :, mc:], True)
            sat_churn.append(float(1 - ((old_sat & taken).sum(1).float() / ms).mean()))
        self.M.copy_(new_M)
        self.last_core_churn = float((old_M[..., :mc] != new_M[..., :mc]).float().mean())
        churn = sum(self._churn(old_M[t], new_M[t]) for t in range(self.C)) / self.C
        return {"membership_churn_rate": churn, "sat_churn_rate": sum(sat_churn) / self.C,
                "core_churn": self.last_core_churn, "share_penalty": sp}

    def _churn(self, old_M, new_M):
        G, N = self.G, self.N
        old_b = torch.zeros(G, N, dtype=torch.bool, device=old_M.device).scatter_(1, old_M, True)
        new_b = torch.zeros(G, N, dtype=torch.bool, device=old_M.device).scatter_(1, new_M, True)
        kept = (old_b & new_b).sum(1).float()
        return float(1 - (kept / self.m).mean())

    # ---- structural metrics (spec 3.2) ----
    @torch.no_grad()
    def structure_metrics(self):
        if self.core_sat:
            return self._core_sat_metrics()
        out = self._table_metrics(self.M)
        if self.proto:
            Pn = F.normalize(self.P_proto.float(), dim=-1)
            cos = Pn @ Pn.t()
            out["proto_div"] = float(self.proto_div())
            out["proto_max_cos"] = float(cos[~torch.eye(self.G, dtype=torch.bool, device=cos.device)].max())
        return out

    @torch.no_grad()
    def _core_sat_metrics(self):
        """Per-round circuit metrics averaged over rounds; coverage = cells used by any round."""
        G, N, mc = self.G, self.N, self.m_core
        per = [self._table_metrics(self.M[t]) for t in range(self.C)]
        out = {k: float(sum(p[k] for p in per) / len(per)) for k in per[0]}
        out["cell_max_overlap"] = max(p["cell_max_overlap"] for p in per)
        out["cell_coverage_frac_round_mean"] = out["cell_coverage_frac"]
        out["cell_coverage_frac"] = float(torch.zeros(N, dtype=torch.bool, device=self.M.device)
                                          .scatter_(0, self.M.reshape(-1), True).float().mean())
        if self.C >= 2:
            sat = [torch.zeros(G, N, device=self.M.device).scatter_(1, self.M[t, :, mc:], 1.0) for t in (0, 1)]
            inter = (sat[0] * sat[1]).sum(1)
            out["xround_sat_jaccard"] = float((inter / (2 * (self.m - mc) - inter)).mean())
            full = [torch.zeros(G, N, device=self.M.device).scatter_(1, self.M[t], 1.0) for t in (0, 1)]
            inter = (full[0] * full[1]).sum(1)
            out["xround_M_jaccard"] = float((inter / (2 * self.m - inter)).mean())
        out["core_churn"] = self.last_core_churn
        return out

    @torch.no_grad()
    def _table_metrics(self, Mt):
        G, N, m = self.G, self.N, self.m
        B = torch.zeros(G, N, device=Mt.device).scatter_(1, Mt, 1.0)
        inter = B @ B.t()
        union = 2 * m - inter
        jac = inter / union
        off = ~torch.eye(G, dtype=torch.bool, device=jac.device)
        adj = torch.stack([jac[g, (g + 1) % G] for g in range(G)])
        mult = B.sum(0)
        return {
            "circuit_overlap_jaccard": float(jac[off].mean()),        # mean over all circuit pairs
            "circuit_overlap_jaccard_adj": float(adj.mean()),        # circuits g and g+1 (literal reading of the spec)
            "circuit_overlap_jaccard_max": float(jac[off].max()),
            "cell_coverage_frac": float((mult > 0).float().mean()),
            "cell_max_overlap": int(mult.max()),
        }

    @torch.no_grad()
    def pop_routing_stats(self):
        out = {}
        u = self._usage
        if u.sum() > 0:
            p = u / u.sum(1, keepdim=True).clamp_min(1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(1) / math.log(self.G)   # 1.0 = perfectly balanced
            out["router_usage_entropy"] = [round(float(e), 4) for e in ent]
            out["router_max_load"] = [round(float(v), 4) for v in p.max(1).values]
        J = self._joint
        if J.sum() > 0:
            out["cross_round_asymmetry"] = float((J - J.t()).norm() / J.norm().clamp_min(1e-8))
        self._usage.zero_(); self._joint.zero_()
        return out


# --------------------------------------------------------------------------- PEER-CoE-Free control
class PeerFreeFFN(nn.Module):
    """PEER-CoE-Free (spec 4 control): the same cell pool (U, W_gate, V in R^{N x d}, d_cell = 1) and the
    same C-round relay, but no circuits. In round t every token freely picks K_t = H * k single cells
    with PEER product-key retrieval (H heads, top-k each, keys shared by the heads):

        q_h = Q_t,h^T x^(t-1),  score(i=(a,b)) = q_h[:d/2] . K1_t[a] + q_h[d/2:] . K2_t[b]   (N = n_sub^2)
        x^(t) = x^(t-1) + 1/sqrt(C) * sum_h sum_{i in top-k_h} w_{h,i} * SiLU(x.w_gate_i) (x.u_i) v_i
        w_h = gate_scale * k * softmax_fp32(top-k scores of head h)
        y = x^(C) + E_shared(x^(0))

    This is the per-token gather the spec contrasts with circuit packing (gate 3: throughput)."""

    def __init__(self, cfg: ModelConfig, gcfg: GroupingConfig):
        super().__init__()
        N, d, C = cfg.n_cells, cfg.d_model, cfg.n_rounds
        H, k, dk = cfg.peer_heads, cfg.peer_topk, cfg.peer_key_dim
        n_sub = int(round(math.sqrt(N)))
        assert n_sub * n_sub == N, "product keys need N to be a perfect square (16,384 = 128^2)"
        assert k <= n_sub and dk % 2 == 0
        self.N, self.d, self.C, self.H, self.k, self.dk, self.n_sub = N, d, C, H, k, dk, n_sub
        self.K_t = H * k
        self.gcfg = gcfg
        self.cfg = cfg

        self.U = nn.Parameter(torch.empty(N, d))
        self.W_gate = nn.Parameter(torch.empty(N, d))
        self.V = nn.Parameter(torch.empty(N, d))
        for p in (self.U, self.W_gate, self.V):
            p.is_cell_pool = True
        # C independent retrieval routers: query projection + two sub-key tables per round
        self.queries = nn.ParameterList([nn.Parameter(torch.empty(d, H * dk)) for _ in range(C)])
        self.keys1 = nn.ParameterList([nn.Parameter(torch.empty(n_sub, dk // 2)) for _ in range(C)])
        self.keys2 = nn.ParameterList([nn.Parameter(torch.empty(n_sub, dk // 2)) for _ in range(C)])
        for p in list(self.queries) + list(self.keys1) + list(self.keys2):
            p.is_router = True
        self.shared = SwiGLU(d, cfg.d_shared)

        self.register_buffer("_usage", torch.zeros(C, N), persistent=False)       # picks per cell, log window
        self.register_buffer("_ever", torch.zeros(N, dtype=torch.bool), persistent=False)
        self.collect_stats = False   # no co-activation statistics: there is nothing to regroup
        self.swap_rounds = False

    @torch.no_grad()
    def reset_parameters(self, generator=None):
        cfg = self.cfg
        a_uw = 1.0 / math.sqrt(self.d)
        a_v = 1.0 / math.sqrt(self.C * self.K_t * self.d)      # same as 1/sqrt(C*k*m*d): K_t = k*m = 512
        if cfg.init_arg_is_variance:
            a_uw, a_v = math.sqrt(a_uw), math.sqrt(a_v)
        self.U.normal_(0.0, a_uw, generator=generator)
        self.W_gate.normal_(0.0, a_uw, generator=generator)
        self.V.normal_(0.0, a_v, generator=generator)
        key_std = cfg.peer_key_init_std or 1.0 / math.sqrt(self.dk // 2)
        for t in range(self.C):
            self.queries[t].normal_(0.0, cfg.router_init_std, generator=generator)
            self.keys1[t].normal_(0.0, key_std, generator=generator)
            self.keys2[t].normal_(0.0, key_std, generator=generator)

    # ---- product-key retrieval for one round ----
    def retrieve(self, x, t):
        """x: [n, d]. Returns cell ids [n, H, k], weights [n, H, k] (fp32), lb loss (scalar)."""
        n = x.shape[0]
        H, k, half, n_sub = self.H, self.k, self.dk // 2, self.n_sub
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = (x.float() @ self.queries[t].float()).view(n, H, self.dk)
            s1 = q[..., :half] @ self.keys1[t].float().t()                  # [n, H, n_sub]
            s2 = q[..., half:] @ self.keys2[t].float().t()
            with torch.no_grad():   # exact top-k of s1[a] + s2[b]: the winners lie in top-k(s1) x top-k(s2)
                v1, i1 = s1.topk(k, dim=-1)
                v2, i2 = s2.topk(k, dim=-1)
                comb = (v1[..., :, None] + v2[..., None, :]).flatten(-2)    # [n, H, k*k]
                best = comb.topk(k, dim=-1).indices
                a = i1.gather(-1, best // k)
                b = i2.gather(-1, best % k)
            score = s1.gather(-1, a) + s2.gather(-1, b)                     # differentiable, [n, H, k]
            w = torch.softmax(score, dim=-1) * (self.cfg.peer_gate_scale * k)
            cells = a * n_sub + b
            # load balance over the N cells, per head (Switch-style N * sum_i f_i P_i; 1.0 = balanced).
            # The full softmax over all N = n_sub^2 cells factorises: P(a, b) = softmax(s1)_a * softmax(s2)_b.
            p1, p2 = torch.softmax(s1, -1), torch.softmax(s2, -1)
            P = torch.einsum("nha,nhb->hab", p1, p2).reshape(H, -1) / n     # [H, N]
            f = torch.zeros(H, self.N, device=x.device)
            f.scatter_add_(1, cells.detach().permute(1, 0, 2).reshape(H, -1),
                           torch.ones(H, n * k, device=x.device))
            f = f / (n * k)
            lb = self.N * (f * P).sum(-1).mean()
        return cells, w, lb

    def _cells_out(self, xs, idx, w):
        """xs [c, d], idx [c, K], w [c, K] -> sum_j w_j * SiLU(x.w_gate_j) (x.u_j) v_j  ([c, d])."""
        ug = F.embedding(idx, self.U).to(xs.dtype)                          # [c, K, d]  per-token gather
        gg = F.embedding(idx, self.W_gate).to(xs.dtype)
        xu = torch.bmm(ug, xs[:, :, None]).squeeze(-1)                      # [c, K]
        xg = torch.bmm(gg, xs[:, :, None]).squeeze(-1)
        h = F.silu(xg) * xu
        coef = (h.float() * w).to(self.V.dtype)
        return F.embedding_bag(idx, self.V, per_sample_weights=coef, mode="sum").to(xs.dtype)

    def forward(self, x0):
        B, T, d = x0.shape
        x0f = x0.reshape(-1, d)
        n = x0f.shape[0]
        x = x0f
        lb_total = x0f.new_zeros((), dtype=torch.float32)
        order = list(range(self.C))[::-1] if self.swap_rounds else list(range(self.C))
        chunk = max(1, self.cfg.peer_token_chunk)
        for t in order:
            cells, w, lb = self.retrieve(x, t)
            lb_total = lb_total + lb
            idx = cells.reshape(n, -1)
            wf = w.reshape(n, -1)
            if self.training:
                with torch.no_grad():
                    self._usage[t] += torch.bincount(idx.reshape(-1), minlength=self.N).float()
            parts = []
            for s in range(0, n, chunk):
                args = (x[s:s + chunk], idx[s:s + chunk], wf[s:s + chunk])
                if torch.is_grad_enabled():   # recompute the [chunk, K, d] gathers in backward
                    parts.append(checkpoint(self._cells_out, *args, use_reentrant=False))
                else:
                    parts.append(self._cells_out(*args))
            x = x + torch.cat(parts, 0) / math.sqrt(self.C)
        y_minus_x0 = (x - x0f) + self.shared(x0f)
        return y_minus_x0.view(B, T, d), lb_total / self.C

    # ---- interface shared with DynamicCircuitFFN (no-ops / usage-based metrics) ----
    def commit_stats(self):
        pass

    def regroup(self, generator=None):
        raise RuntimeError("PEER-CoE-Free has no circuits to regroup")

    @torch.no_grad()
    def structure_metrics(self):
        used = self._usage.sum(0) > 0
        self._ever |= used
        return {
            "cell_coverage_frac": float(used.float().mean()),        # cells picked at least once in this log window
            "cell_coverage_frac_ever": float(self._ever.float().mean()),
        }

    @torch.no_grad()
    def pop_routing_stats(self):
        out = {}
        u = self._usage
        if u.sum() > 0:
            p = u / u.sum(1, keepdim=True).clamp_min(1)
            ent = -(p * p.clamp_min(1e-12).log()).sum(1) / math.log(self.N)   # over cells, 1.0 = balanced
            out["router_usage_entropy"] = [round(float(e), 4) for e in ent]
            out["router_max_load"] = [round(float(v), 6) for v in p.max(1).values]
        self._usage.zero_()
        return out


# --------------------------------------------------------------------------- model
class SharedCellPool(nn.Module):
    """unipool_coe: one U / W_gate / V pool used by every CoME layer (each layer keeps its own M, A, routers)."""

    def __init__(self, n_cells, d):
        super().__init__()
        self.N = n_cells
        self.U = nn.Parameter(torch.empty(n_cells, d))
        self.W_gate = nn.Parameter(torch.empty(n_cells, d))
        self.V = nn.Parameter(torch.empty(n_cells, d))
        for p in (self.U, self.W_gate, self.V):
            p.is_cell_pool = True


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, gcfg: GroupingConfig, use_come: bool, pool=None):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.use_come = use_come and cfg.arm != "dense_iso"
        if cfg.arm == "dense_iso" and (use_come or cfg.dense_iso_scope == "all"):
            self.ffn = SwiGLU(cfg.d_model, cfg.iso_width())       # Iso-Active-Compute dense control
        elif not use_come:
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff_dense)
        elif cfg.arm == "peer_free":
            self.ffn = PeerFreeFFN(cfg, gcfg)
        else:
            self.ffn = DynamicCircuitFFN(cfg, gcfg, pool=pool)

    def forward(self, h, cos, sin):
        h = h + self.attn(self.norm1(h), cos, sin)
        if self.use_come:
            delta, lb = self.ffn(self.norm2(h))
            return h + delta, lb
        return h + self.ffn(self.norm2(h)), None


class CoMEv2(nn.Module):
    def __init__(self, cfg: ModelConfig, gcfg: GroupingConfig, seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.cell_pool = SharedCellPool(cfg.unipool_n_cells, cfg.d_model) \
            if cfg.arm == "unipool_coe" and cfg.come_layers else None
        self.blocks = nn.ModuleList(
            [Block(cfg, gcfg, i in set(cfg.come_layers), self.cell_pool) for i in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        cos, sin = rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head, cfg.rope_base, "cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init(seed)

    @torch.no_grad()
    def _init(self, seed):
        gen = torch.Generator().manual_seed(seed)
        std = self.cfg.init_std
        res_std = std / math.sqrt(2 * self.cfg.n_layer)      # DEFAULT GPT-2 style residual scaling
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.normal_(0.0, res_std if getattr(mod, "is_residual_out", False) else std, generator=gen)
            elif isinstance(mod, nn.Embedding):
                mod.weight.normal_(0.0, std, generator=gen)
        if self.cell_pool is not None:
            a_uw, a_v = DynamicCircuitFFN.cell_init_std(self.cfg)
            self.cell_pool.U.normal_(0.0, a_uw, generator=gen)
            self.cell_pool.W_gate.normal_(0.0, a_uw, generator=gen)
            self.cell_pool.V.normal_(0.0, a_v, generator=gen)
        for m_ in self.come_modules():
            m_.reset_parameters(gen)

    @torch.no_grad()
    def cross_layer_metrics(self):
        """unipool_coe: how different the layers' circuit tables are (all layers index the same pool)."""
        mods = self.come_modules()
        if self.cell_pool is None or len(mods) < 2:
            return {}
        N = self.cell_pool.N
        cover = [torch.zeros(N, dtype=torch.bool).scatter_(0, m.M.reshape(-1).cpu(), True) for m in mods]
        Bs = [torch.zeros(m.G, N).scatter_(1, m.M.cpu(), 1.0) for m in mods]
        set_j, best_j = [], []
        for a in range(len(mods)):
            for b in range(a + 1, len(mods)):
                set_j.append(float((cover[a] & cover[b]).sum() / (cover[a] | cover[b]).sum()))
                inter = Bs[a] @ Bs[b].t()
                jac = inter / (mods[a].m + mods[b].m - inter)
                best_j.append(float(jac.max(1).values.mean()))
        union = torch.stack(cover).any(0)
        return {"xlayer_cell_set_jaccard": sum(set_j) / len(set_j),
                "xlayer_circuit_best_match_jaccard": sum(best_j) / len(best_j),
                "unipool_union_coverage": float(union.float().mean())}

    def come_modules(self):
        return [b.ffn for b in self.blocks if b.use_come]

    def forward(self, idx, targets=None):
        B, T = idx.shape
        h = self.embed(idx)
        lb = h.new_zeros((), dtype=torch.float32)
        n_come = 0
        for blk in self.blocks:
            h, lb_i = blk(h, self.rope_cos, self.rope_sin)
            if lb_i is not None:
                lb, n_come = lb + lb_i, n_come + 1
        logits = self.lm_head(self.norm_f(h))
        lb = lb / max(n_come, 1)
        if targets is None:
            return logits, lb
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, lb

    # ---- parameter groups for separate grad-norm monitoring (spec 3.3) ----
    def param_groups(self):
        cell, router, backbone = [], [], []
        seen = set()
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if getattr(p, "is_cell_pool", False):
                cell.append(p)
            elif getattr(p, "is_router", False):
                router.append(p)
            else:
                backbone.append(p)
        return {"backbone": backbone, "circuit_router": router, "cell_pool": cell}

    def _ffn_width(self, b):
        """Active FFN hidden width per token in one block (dense: d_ff; CoME: C*k*m active cells + d_shared)."""
        if not b.use_come:
            return b.ffn.w_up.out_features
        c = self.cfg
        cells = c.peer_heads * c.peer_topk if c.arm == "peer_free" else c.k_grp * c.circuit_size
        return c.n_rounds * cells + c.d_shared

    def count_params(self):
        groups = self.param_groups()
        total = sum(p.numel() for g in groups.values() for p in g)
        emb = self.embed.weight.numel()
        return {
            "total": total,
            "non_embedding": total - emb,
            "cell_pool": sum(p.numel() for p in groups["cell_pool"]),
            "circuit_router": sum(p.numel() for p in groups["circuit_router"]),
            "ffn_hidden_per_layer": [self._ffn_width(b) for b in self.blocks],
            "active_cells_per_token_per_layer": (
                self.cfg.n_rounds * (self.cfg.peer_heads * self.cfg.peer_topk if self.cfg.arm == "peer_free"
                                     else self.cfg.k_grp * self.cfg.circuit_size)
                if self.come_modules() else 0),
        }
