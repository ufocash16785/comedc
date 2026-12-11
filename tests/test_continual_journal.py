"""Step 4: intersection-protection filter, sparse atomic editor, exact per-segment rollback."""
import torch

from config import ModelConfig, GroupingConfig
from continual import SparseAtomicEditor, overlap_counts, select_editable_cells
from model import CoMEv2


def make_model(arm="dyn_coe", seed=0):
    mc = ModelConfig(arm=arm, vocab_size=256, n_layer=4, d_model=64, n_head=4, d_ff_dense=128, max_seq_len=64,
                     come_layers=[1, 3], n_cells=512, n_circuits=8, circuit_size=64, d_shared=16,
                     unipool_n_cells=1024).apply_arm()
    model = CoMEv2(mc, GroupingConfig(share_penalty=0.0, max_overlap=4), seed=seed)
    g = torch.Generator().manual_seed(seed + 10)
    with torch.no_grad():          # give M real overlap: every circuit wants the same hot cells
        for m in model.come_modules():
            m.A.uniform_(0, 1, generator=g); m.A_obs.fill_(10)
            hot = torch.randperm(m.N, generator=g)[:96]
            m.A[:, hot] += 2.0
            m.regroup(generator=g)
    model.eval()
    return model


def snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def data(seed=0):
    g = torch.Generator().manual_seed(seed)
    fact = torch.randint(0, 256, (1, 33), generator=g)
    background = torch.randint(0, 256, (8, 64), generator=g)
    probe = torch.randint(0, 256, (4, 64), generator=g)
    return fact[:, :-1], fact[:, 1:], background, probe


def test_filter_prefers_low_overlap_cells():
    model = make_model()
    fx, fy, bg, _ = data()
    sel = select_editable_cells(model, fx, bg, edit_top_cells=100)
    r_all = overlap_counts(model)
    layers = dict((i, b.ffn) for i, b in enumerate(model.blocks) if b.use_come)
    picked_r = torch.cat([r_all[id(layers[li].U)][c].float() for li, c in sel["cells"].items()])
    cand_r = torch.cat([sel["r"][li].float() for li in sel["candidates"]])
    g = torch.Generator().manual_seed(5)
    rand_r = cand_r[torch.randperm(cand_r.numel(), generator=g)[:picked_r.numel()]]
    print(f"\nmean overlap r: selected {picked_r.mean():.3f}  random candidates {rand_r.mean():.3f}  "
          f"candidate max {int(cand_r.max())}")
    assert cand_r.max() >= 2, "test model must have overlapping cells"
    assert picked_r.mean() < rand_r.mean() - 0.3
    assert picked_r.max() <= torch.sort(cand_r).values[picked_r.numel() - 1]    # exactly the lowest-r cells


def test_edit_touches_only_S_and_rollback_is_bit_exact():
    model = make_model()
    fx, fy, bg, probe = data()
    sel = select_editable_cells(model, fx, bg, edit_top_cells=200)
    ed = SparseAtomicEditor(model, sel, lr=1e-2)
    before = snapshot(model)
    with torch.no_grad():
        logits0, _ = model(probe)
    info = ed.edit(fx, fy, steps=60, segment_id="fact-A")
    print("\nedit:", info)
    assert info["loss_after"] < 0.9 * info["loss_before"], info      # >= 10% lower on the fact

    after = snapshot(model)
    rows_by_param = {id(p): rows for p, _, rows in ed.targets}
    for name, p in model.named_parameters():
        p0, p1 = before[name], after[name]
        if id(p) in rows_by_param:
            mask = torch.ones(p0.shape[0], dtype=torch.bool)
            mask[rows_by_param[id(p)]] = False
            assert torch.equal(p0[mask], p1[mask]), f"{name}: a row outside S changed"
        else:
            assert torch.equal(p0, p1), f"{name} must be frozen (routers, shared experts, attention, backbone)"
    assert any(not torch.equal(before[n], after[n]) for n in before if n.endswith("V")), "S rows must change"

    ed.rollback("fact-A")
    with torch.no_grad():
        logits1, _ = model(probe)
    diff = (logits1 - logits0).abs().max().item()
    print("rollback max_abs_diff:", diff, "inexact elements:", info["inexact_elements"])
    assert diff == 0.0
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), n


def test_two_segments_lifo_rollback_is_bit_exact():
    model = make_model(seed=1)
    fx, fy, bg, probe = data(1)
    gx, gy, _, _ = data(2)
    sel = select_editable_cells(model, fx, bg, edit_top_cells=150)
    ed = SparseAtomicEditor(model, sel, lr=1e-2)
    base = snapshot(model)
    ed.edit(fx, fy, steps=20, segment_id="s1")
    mid = snapshot(model)
    ed.edit(gx, gy, steps=20, segment_id="s2")
    assert ed.rollback("s2")["lifo"]
    assert all(torch.equal(p, mid[n]) for n, p in model.named_parameters())
    assert ed.rollback("s1")["lifo"]
    assert all(torch.equal(p, base[n]) for n, p in model.named_parameters())


def test_unipool_shared_rows_edited_once():
    model = make_model("unipool_coe")
    fx, fy, bg, probe = data(3)
    sel = select_editable_cells(model, fx, bg, edit_top_cells=120)
    ed = SparseAtomicEditor(model, sel)
    assert len(ed.targets) == 3, "one shared pool -> one U, W_gate, V target"
    before = snapshot(model)
    with torch.no_grad():
        l0, _ = model(probe)
    ed.edit(fx, fy, steps=10, segment_id="u")
    ed.rollback("u")
    with torch.no_grad():
        l1, _ = model(probe)
    assert (l1 - l0).abs().max().item() == 0.0
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_fp32_delta_would_not_be_exact():
    """Why the journal keeps delta in float64: W_after - (W_after - W_before) in fp32 can round."""
    w0 = torch.tensor([1e-8, 3e-9, 0.1], dtype=torch.float32)
    w1 = torch.tensor([1.0, 0.5, 0.1000001], dtype=torch.float32)
    fp32_back = w1 - (w1 - w0)
    assert not torch.equal(fp32_back, w0)
    d64 = w1.double() - w0.double()
    assert torch.equal((w1.double() - d64).float(), w0)
