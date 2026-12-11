"""core_sat_coe (plan 2, stage 2): fixed core cells + per-round satellite tables M[t], A[t]."""
import copy
import math

import pytest
import torch

from config import ModelConfig, GroupingConfig, TrainConfig
from continual import SparseAtomicEditor, select_editable_cells
from model import CoMEv2, DynamicCircuitFFN
from train import train

SMALL = dict(vocab_size=512, n_layer=4, d_model=128, n_head=4, d_ff_dense=256, max_seq_len=128,
             come_layers=[1, 3], n_cells=1024, n_circuits=16, circuit_size=64, d_shared=32)


def small_ffn(seed=0, dispatch="loop", **gkw):
    mc = ModelConfig(arm="core_sat_coe", d_model=64, n_cells=1024, n_circuits=16, circuit_size=64, d_shared=16,
                     circuit_dispatch=dispatch, bmm_max_pad=1e9).apply_arm()
    f = DynamicCircuitFFN(mc, GroupingConfig(**gkw))
    f.reset_parameters(torch.Generator().manual_seed(seed))
    return f


def check_tables(f, core0=None):
    mc = f.m_core
    core = f.M[:, :, :mc]
    assert (core == core[0:1]).all(), "every round shares the same core cells"
    if core0 is not None:
        assert torch.equal(core[0], core0), "core columns changed"
    c = core[0].reshape(-1)
    assert c.unique().numel() == c.numel(), "core cells are disjoint across circuits"
    for t in range(f.C):
        for g in range(f.G):
            row = f.M[t, g]
            assert row.unique().numel() == f.m, "a cell appears twice in one circuit"
            assert not torch.isin(row[mc:], row[:mc]).any(), "satellite repeats its own core cell"


def test_init_shapes_and_tables():
    f = small_ffn()
    assert f.M.shape == (2, 16, 64) and f.A.shape == (2, 16, 1024) and f.A_obs.shape == (2, 16, 1024)
    assert f.m_core == 32
    check_tables(f)
    assert torch.equal(f.M[0], f.M[1]), "satellites start from the same table in every round"
    assert f.structure_metrics()["cell_coverage_frac"] == 1.0


def test_regroup_keeps_core_and_moves_satellites_per_round():
    f = small_ffn()
    core0 = f.M[0, :, : f.m_core].clone()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        f.A.uniform_(0, 1, generator=g); f.A_obs.fill_(10)
        f.A[0, :, :128] += 2.0          # round 0 prefers cells 0..127, round 1 cells 896..1023
        f.A[1, :, -128:] += 2.0
    old = f.M.clone()
    for _ in range(3):
        out = f.regroup(generator=g)
        assert out["core_churn"] == 0.0
        check_tables(f, core0)
    assert out["sat_churn_rate"] > 0 and not torch.equal(old[:, :, f.m_core:], f.M[:, :, f.m_core:])
    met = f.structure_metrics()
    assert met["core_churn"] == 0.0 and met["xround_sat_jaccard"] < 1.0
    assert not torch.equal(f.M[0, :, f.m_core:], f.M[1, :, f.m_core:])
    # satellite overlap cap counts satellite memberships of one round
    for t in range(2):
        cnt = torch.bincount(f.M[t, :, f.m_core:].reshape(-1), minlength=f.N)
        assert cnt.max() <= f.gcfg.max_overlap


@pytest.mark.parametrize("swap", [False, True])
def test_dispatch_equivalence_and_per_round_stats(swap):
    a = small_ffn(dispatch="batched", stats_candidates=0)
    with torch.no_grad():                       # make the two rounds' tables differ
        a.A.uniform_(0, 1, generator=torch.Generator().manual_seed(2)); a.A_obs.fill_(10)
        a.regroup(generator=torch.Generator().manual_seed(3))
    b = copy.deepcopy(a); b.cfg = copy.deepcopy(a.cfg); b.cfg.circuit_dispatch = "loop"
    a.train(); b.train(); a.collect_stats = b.collect_stats = True
    a.swap_rounds = b.swap_rounds = swap
    x = torch.randn(2, 48, 64, generator=torch.Generator().manual_seed(4))
    ya, la = a(x); yb, lb = b(x)
    (ya.square().sum() + la).backward(); (yb.square().sum() + lb).backward()
    assert a.last_impl == "batched" and b.last_impl == "loop"
    assert (ya - yb).abs().max() < 1e-5 and abs(la.item() - lb.item()) < 1e-5
    for n in ("U", "W_gate", "V"):
        assert (getattr(a, n).grad - getattr(b, n).grad).abs().max() < 1e-5, n
    for ra, rb in zip(a.routers, b.routers):
        assert (ra.grad - rb.grad).abs().max() < 1e-5
    assert (a._stat_sum - b._stat_sum).abs().max() < 1e-5 and torch.equal(a._stat_cnt, b._stat_cnt)
    # statistics land in the block of the round whose table was used
    cnt = a._stat_cnt.view(2, a.G, a.N)
    for t in range(2):
        seen = cnt[t] > 0
        member = torch.zeros(a.G, a.N, dtype=torch.bool).scatter_(1, a.M[t], True)
        assert seen.any() and not (seen & ~member).any()


def test_full_size_params_and_active_cells():
    for layers in ([4, 8], [1, 3, 5, 7, 9, 11]):
        pa = CoMEv2(ModelConfig(arm="dyn_coe", come_layers=list(layers)).apply_arm(), GroupingConfig()).count_params()
        m = CoMEv2(ModelConfig(arm="core_sat_coe", come_layers=list(layers)).apply_arm(), GroupingConfig())
        pb = m.count_params()
        assert pb["total"] == pa["total"] and pb["active_cells_per_token_per_layer"] == 1024
        cm = m.come_modules()[0]
        assert cm.M.shape == (2, 32, 512) and cm.m_core == 256
        check_tables(cm)
        del m


def test_400_step_training_core_fixed_satellites_diverge(tmp_path):
    mc = ModelConfig(arm="core_sat_coe", **SMALL)
    gc = GroupingConfig(regroup_every=40, stats_candidates=256, stats_tokens_per_circuit=32)
    tc = TrainConfig(total_steps=400, batch_size=8, grad_accum=1, seq_len=32, lr=3e-3, warmup_steps=30,
                     log_every=40, eval_every=399, eval_iters=2, ckpt_every=0, out_dir=str(tmp_path), seed=0)
    ref = CoMEv2(copy.deepcopy(mc).apply_arm(), gc, seed=tc.seed)          # same init as train()
    core0 = [m.M[0, :, : m.m_core].clone() for m in ref.come_modules()]
    model, hist = train(mc, gc, tc, verbose=False)
    s = [h for h in hist if "loss" in h]
    assert all(math.isfinite(h["loss"]) for h in s) and s[-1]["loss"] < s[0]["loss"]
    for p in model.parameters():
        assert torch.isfinite(p).all()
    regroups = [h for h in hist if "core_churn" in h and "membership_churn_rate" in h]
    assert len(regroups) >= 5 and all(h["core_churn"] == 0.0 for h in regroups)
    assert all(h["sat_churn_rate"] > 0 for h in regroups)
    for m, c0 in zip(model.come_modules(), core0):
        check_tables(m, c0)
        assert not torch.equal(m.M[0, :, m.m_core:], m.M[1, :, m.m_core:])
    last = s[-1]
    print({k: last[k] for k in ("cell_coverage_frac", "circuit_overlap_jaccard", "xround_sat_jaccard",
                                "xround_M_jaccard", "core_churn")},
          "sat churn", [round(h["sat_churn_rate"], 3) for h in regroups])
    assert last["xround_sat_jaccard"] < 1.0


def make_edit_model():
    mc = ModelConfig(arm="core_sat_coe", vocab_size=256, n_layer=4, d_model=64, n_head=4, d_ff_dense=128,
                     max_seq_len=64, come_layers=[1, 3], n_cells=512, n_circuits=8, circuit_size=64,
                     d_shared=16).apply_arm()
    model = CoMEv2(mc, GroupingConfig(share_penalty=0.0, max_overlap=4), seed=0)
    g = torch.Generator().manual_seed(10)
    with torch.no_grad():
        for m in model.come_modules():
            m.A.uniform_(0, 1, generator=g); m.A_obs.fill_(10)
            m.regroup(generator=g)
    return model.eval()


def test_continual_protects_core_and_rollback_is_bit_exact():
    model = make_edit_model()
    g = torch.Generator().manual_seed(0)
    fact = torch.randint(0, 256, (1, 33), generator=g)
    fx, fy = fact[:, :-1], fact[:, 1:]
    bg = torch.randint(0, 256, (8, 64), generator=g)
    probe = torch.randint(0, 256, (4, 64), generator=g)
    layers = dict((i, b.ffn) for i, b in enumerate(model.blocks) if b.use_come)

    loose = select_editable_cells(model, fx, bg, edit_top_cells=10 ** 6, protect_core_cells=False)
    assert any(torch.isin(c, layers[li].core_cells()).any() for li, c in loose["cells"].items()), \
        "without protection the candidates include core cells"
    sel = select_editable_cells(model, fx, bg, edit_top_cells=150)
    for li, c in sel["cells"].items():
        assert c.numel() > 0 and not torch.isin(c, layers[li].core_cells()).any()
        assert sel["excluded_core"][li] > 0
    ed = SparseAtomicEditor(model, sel, lr=1e-2)
    with torch.no_grad():
        logits0, _ = model(probe)
    info = ed.edit(fx, fy, steps=30, segment_id="fact")
    assert info["loss_after"] < info["loss_before"]
    with torch.no_grad():
        logits_mid, _ = model(probe)
    assert (logits_mid - logits0).abs().max() > 0
    ed.rollback("fact")
    with torch.no_grad():
        logits1, _ = model(probe)
    diff = float((logits1 - logits0).abs().max())
    print("rollback max_abs_diff", diff)
    assert diff == 0.0
