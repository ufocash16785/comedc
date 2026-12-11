"""Parameter / active-compute parity of the full-size arms, and the circuit gate scale (Step 1)."""
import pytest
import torch

from config import ModelConfig, GroupingConfig
from model import CoMEv2

LAYER_SETS = {"[4,8]": [4, 8], "[1,3,5,7,9,11]": [1, 3, 5, 7, 9, 11]}
CELL_ARMS = ["dyn_coe", "dyn_flat", "coe_fixed", "peer_free"]


def build(arm, layers, **kw):
    mc = ModelConfig(arm=arm, come_layers=list(layers), **kw).apply_arm()
    return mc, CoMEv2(mc, GroupingConfig(), seed=0)


@pytest.mark.parametrize("layers_name", list(LAYER_SETS))
def test_cell_arms_param_and_active_parity(layers_name):
    layers = LAYER_SETS[layers_name]
    counts = {}
    for arm in CELL_ARMS:
        _, model = build(arm, layers)
        pc = model.count_params()
        counts[arm] = pc["total"]
        assert pc["active_cells_per_token_per_layer"] == 1024, (arm, pc)
        for i, w in enumerate(pc["ffn_hidden_per_layer"]):
            assert w == (1280 if i in layers else 2048), (arm, i, w)
        del model
    ref = counts["dyn_coe"]
    for arm, n in counts.items():
        assert abs(n - ref) / ref < 0.01, f"{arm} total params {n} vs dyn_coe {ref} ({100 * (n - ref) / ref:+.2f}%)"


def test_dense_baselines():
    _, d = build("dense", [])
    pc = d.count_params()
    assert abs(pc["non_embedding"] / 1e6 - 84.95) < 0.01 and abs(pc["total"] / 1e6 - 123.55) < 0.01
    assert pc["ffn_hidden_per_layer"] == [2048] * 12
    _, iso = build("dense_iso", [1, 3, 5, 7, 9, 11])
    assert iso.count_params()["ffn_hidden_per_layer"] == [1280] * 12 and not iso.come_modules()
    _, iso2 = build("dense_iso", [4, 8], dense_iso_scope="come_layers")
    assert iso2.count_params()["ffn_hidden_per_layer"] == [1280 if i in (4, 8) else 2048 for i in range(12)]


def one_step_grad_norms(arm, **kw):
    torch.manual_seed(0)
    mc, model = build(arm, [4, 8], **kw)
    x = torch.randint(0, mc.vocab_size, (2, 64), generator=torch.Generator().manual_seed(1))
    y = torch.randint(0, mc.vocab_size, (2, 64), generator=torch.Generator().manual_seed(2))
    _, loss, lb = model(x, y)
    (loss + 0.01 * lb).backward()
    g = {k: float(torch.stack([p.grad.norm() for p in v if p.grad is not None]).norm())
         for k, v in model.param_groups().items()}
    assert all(torch.isfinite(torch.tensor(v)) for v in g.values())
    return g


def test_gate_scale_restores_grad_magnitude():
    peer = one_step_grad_norms("peer_free")
    new = one_step_grad_norms("dyn_coe", gate_scale_by_g=True)
    old = one_step_grad_norms("dyn_coe", gate_scale_by_g=False)
    print("\npeer_free", peer, "\ndyn_coe gate x G", new, "\ndyn_coe gate x 1", old)
    for k in ("cell_pool", "circuit_router"):
        r_new, r_old = new[k] / peer[k], old[k] / peer[k]
        # same order of magnitude as PEER-CoE-Free after the fix (within 10x either way)
        assert 0.1 < r_new < 10, (k, r_new)
        # and the fix is what restored it: the old 1/G gate is clearly smaller
        assert new[k] > 3 * old[k], (k, new[k], old[k])
