"""Stage 2 continual learning for CoME v2 (spec section 5): intersection-protection filter, sparse atomic
editor, and a per-segment undo journal.

    sel = select_editable_cells(model, fact_idx, background_idx, edit_top_cells=2000)
    ed = SparseAtomicEditor(model, sel)
    info = ed.edit(fact_idx, fact_targets, segment_id="fact-1")
    ...
    ed.rollback("fact-1")          # bit-exact undo of that segment

Intersection-protection filter
    Candidate cells are the members of the circuits that the new fact's tokens are routed to (any round,
    any CoME layer). Each candidate gets
      r_i  = number of circuits that contain cell i (summed over every layer that indexes the same pool,
             so a cell shared across layers in unipool_coe counts every use, and over the per-round tables
             of core_sat_coe), and
      bg_i = mean |SiLU(x.w_gate_i) * (x.u_i)| over background tokens x entering that layer (the layer's
             RMSNorm output, i.e. the round-1 input; round-2 inputs are not recomputed per cell).
    Cells are ranked by r_i (low first), then by bg_i (low first), and the first edit_top_cells form the
    editable set S. Low-overlap, rarely-active cells are the least likely to break other circuits.

Sparse atomic editor
    Every parameter is frozen except the rows of U, W_gate and V listed in S. Updates are applied only to
    those rows (Adam on the row slices), so every other row, every router, the shared experts, attention and
    the backbone stay bit-identical. The model runs in eval mode: no co-activation statistics, no regroup.

Journal and exact rollback
    The spec's ledger stores delta = W_after - W_before and undoes a segment with W_S -= delta. In fp32
    that subtraction is NOT exact in general (W_after - (W_after - W_before) can round, e.g. when the two
    values differ in magnitude), so the delta is stored in float64: the difference of two fp32 numbers is
    exact in fp64 whenever their exponents differ by at most 29, and then W_after - delta = W_before exactly.
    At commit time every element is checked; the few elements (if any) where the fp64 path would not be
    exact also keep their fp32 W_before value, and rollback writes that value. report["inexact_elements"]
    says how many there were. Undo is exact for the most recent segment on each row (LIFO); rolling back
    an older segment while a newer one still edits the same rows subtracts the older delta from the current
    weights, which is the spec's "W_S -= delta" but is not bit-identical to "the newer edit alone".
"""
from collections import OrderedDict, defaultdict

import torch
import torch.nn.functional as F

from model import DynamicCircuitFFN

CELL_TENSORS = ("U", "W_gate", "V")


def _come_layers(model):
    return [(i, b.ffn) for i, b in enumerate(model.blocks)
            if b.use_come and isinstance(b.ffn, DynamicCircuitFFN)]


@torch.no_grad()
def _run_recording(model, idx):
    layers = _come_layers(model)
    was = model.training
    model.eval()
    for _, m in layers:
        m.record_routing = True
    try:
        model(idx)
    finally:
        for _, m in layers:
            m.record_routing = False
        model.train(was)
    return {i: (m.last_input, [t.clone() for t in m.last_routing]) for i, m in layers}


@torch.no_grad()
def overlap_counts(model):
    """r_i per pool tensor: number of circuits (over all layers using that pool) containing each cell."""
    counts = {}
    for _, m in _come_layers(model):
        key = id(m.U)
        if key not in counts:
            counts[key] = torch.zeros(m.N, dtype=torch.long, device=m.M.device)
        counts[key] += torch.bincount(m.M.reshape(-1), minlength=m.N)
    return counts


@torch.no_grad()
def select_editable_cells(model, fact_idx, background_idx, edit_top_cells=2000, background_chunk=4096,
                          protect_core_cells=True):
    """Returns {"cells": {layer: LongTensor}, "r": {layer: tensor}, "bg": {layer: tensor},
    "candidates": {layer: LongTensor}, "hit_circuits": {layer: LongTensor}, "excluded_core": {layer: int}}.
    protect_core_cells (core_sat_coe only): drop every core cell (core of any circuit) from the candidates, so
    S holds satellite cells only. If fewer than edit_top_cells satellite candidates exist, S is smaller."""
    layers = dict(_come_layers(model))
    if not layers:
        raise ValueError("model has no circuit CoME layers")
    fact = _run_recording(model, fact_idx)
    back = _run_recording(model, background_idx)
    r_all = overlap_counts(model)
    rows = []          # (r, bg_rank_key, layer, cell)
    info = {"cells": {}, "r": {}, "bg": {}, "candidates": {}, "hit_circuits": {}, "excluded_core": {}}
    for li, m in layers.items():
        _, routing = fact[li]                  # eval forward, rounds in order: routing[t] is round t
        hit = torch.unique(torch.cat([t.reshape(-1) for t in routing]))
        cand = torch.unique(torch.cat([m.round_members(t)[torch.unique(r_t)].reshape(-1)
                                       for t, r_t in enumerate(routing)]))
        if protect_core_cells and m.core_sat:
            keep = ~torch.isin(cand, m.core_cells())
            info["excluded_core"][li] = int((~keep).sum())
            cand = cand[keep]
        xb = back[li][0]
        bg = torch.zeros(cand.numel(), device=cand.device)
        for s in range(0, xb.shape[0], background_chunk):
            x = xb[s:s + background_chunk]
            h = F.silu(x @ m.W_gate[cand].t()) * (x @ m.U[cand].t())
            bg += h.abs().sum(0)
        bg /= max(1, xb.shape[0])
        r = r_all[id(m.U)][cand]
        bg_norm = bg / bg.mean().clamp_min(1e-12)          # comparable across layers
        info["candidates"][li], info["hit_circuits"][li] = cand, hit
        info["r"][li], info["bg"][li] = r, bg
        for j in range(cand.numel()):
            rows.append((int(r[j]), float(bg_norm[j]), li, int(cand[j])))
    rows.sort(key=lambda t: (t[0], t[1]))
    picked = defaultdict(list)
    for r, _, li, c in rows[:edit_top_cells]:
        picked[li].append(c)
    info["cells"] = {li: torch.tensor(sorted(v), dtype=torch.long) for li, v in picked.items()}
    return info


class SparseAtomicEditor:
    def __init__(self, model, selection, lr=1e-2, betas=(0.9, 0.999), eps=1e-8):
        self.model = model
        self.lr, self.betas, self.eps = lr, betas, eps
        layers = dict(_come_layers(model))
        # editable rows per distinct tensor (a shared pool is edited once even if two layers pick a cell)
        rows = OrderedDict()
        for li, cells in selection["cells"].items():
            m = layers[li]
            for name in CELL_TENSORS:
                p = getattr(m, name)
                prev = rows.get(id(p), (p, name, torch.empty(0, dtype=torch.long)))[2]
                rows[id(p)] = (p, name, torch.unique(torch.cat([prev, cells.to(p.device)])))
        self.targets = list(rows.values())         # [(param, name, row_idx)]
        self.journal = OrderedDict()
        self._seg = 0

    def editable_rows(self):
        """[(parameter name in the model, row indices)] for every edited tensor."""
        names = {id(p): n for n, p in self.model.named_parameters()}
        return [(names[id(p)], idx) for p, _, idx in self.targets]

    def _loss(self, idx, targets):
        logits, _ = self.model(idx)
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))

    def edit(self, idx, targets, steps=50, segment_id=None):
        model = self.model
        was_training = model.training
        model.eval()
        flags = {id(p): p.requires_grad for p in model.parameters()}
        for p in model.parameters():
            p.requires_grad_(False)
        for p, _, _ in self.targets:
            p.requires_grad_(True)
        before = [p.detach()[rows].clone() for p, _, rows in self.targets]
        state = [(torch.zeros_like(b), torch.zeros_like(b)) for b in before]
        b1, b2 = self.betas
        try:
            with torch.no_grad():
                loss0 = float(self._loss(idx, targets))
            for step in range(1, steps + 1):
                for p, _, _ in self.targets:
                    p.grad = None
                loss = self._loss(idx, targets)
                loss.backward()
                with torch.no_grad():
                    for (p, _, rows), (m1, m2) in zip(self.targets, state):
                        g = p.grad[rows]
                        m1.mul_(b1).add_(g, alpha=1 - b1)
                        m2.mul_(b2).addcmul_(g, g, value=1 - b2)
                        upd = (m1 / (1 - b1 ** step)) / ((m2 / (1 - b2 ** step)).sqrt() + self.eps)
                        p[rows] = p[rows] - self.lr * upd        # only rows in S are written
            with torch.no_grad():
                loss1 = float(self._loss(idx, targets))
        finally:
            for p in model.parameters():
                p.requires_grad_(flags[id(p)])
                p.grad = None
            model.train(was_training)

        if segment_id is None:
            segment_id = f"seg{self._seg}"
        self._seg += 1
        entries, inexact = [], 0
        with torch.no_grad():
            for (p, name, rows), w0 in zip(self.targets, before):
                w1 = p[rows]
                delta = w1.double() - w0.double()
                bad = (w1.double() - delta).to(w0.dtype) != w0          # fp64 path would not be exact here
                inexact += int(bad.sum())
                entries.append({"param": p, "name": name, "rows": rows, "delta": delta,
                                "fix_mask": bad, "fix_val": w0[bad].clone()})
        self.journal[segment_id] = entries
        return {"segment_id": segment_id, "loss_before": loss0, "loss_after": loss1,
                "edited_rows": {n: int(r.numel()) for n, r in self.editable_rows()},
                "inexact_elements": inexact}

    @torch.no_grad()
    def rollback(self, segment_id):
        """W_S -= delta (in fp64, then cast back), plus the recorded fp32 values where needed."""
        later = list(self.journal)[list(self.journal).index(segment_id) + 1:]
        entries = self.journal.pop(segment_id)
        for e in entries:
            p, rows = e["param"], e["rows"]
            w = (p[rows].double() - e["delta"]).to(p.dtype)
            if not later:                     # exact LIFO undo: also restore the few non-fp64-exact elements
                w[e["fix_mask"]] = e["fix_val"]
            p[rows] = w
        return {"segment_id": segment_id, "lifo": not later}
