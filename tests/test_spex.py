import pytest
import torch

from spex.config import TrainConfig, load_recipe, stage_configs
from spex.models import SPEX, DayWeekInteraction, TimeBase


def make_pair(individual=False, week_days=7, C=5, L=720, S=96):
    torch.manual_seed(0)
    tb = TimeBase(C, L, S, period=24, basis_num=6, individual=individual).eval()
    spex = SPEX(C, L, S, period=24, basis_num=6, individual=individual, week_days=week_days).eval()
    spex.load_state_dict(tb.state_dict(), strict=False)
    return tb, spex


@pytest.mark.parametrize("individual", [False, True])
@pytest.mark.parametrize("S", [96, 336, 720])
def test_shapes(individual, S):
    _, spex = make_pair(individual, S=S)
    assert spex(torch.randn(3, 5, 720)).shape == (3, 5, S)


@pytest.mark.parametrize("individual", [False, True])
def test_zero_init_reproduces_backbone(individual):
    """All new output paths start at zero, so stage 2 starts exactly from the TimeBase forecast."""
    tb, spex = make_pair(individual)
    x = torch.randn(2, 5, 720)
    torch.testing.assert_close(spex(x), tb(x))


def test_day_week_matches_definition():
    """Fast implementation == Delta Y[p, j] = sum_{r,s} E'[p, r] M_s[p, k_j] Q[r, s, j] (Eq. W1-W2)."""
    torch.manual_seed(1)
    P, N, No, K, R, Rw = 24, 30, 14, 7, 6, 2
    block = DayWeekInteraction(P, N, No, K, R, Rw)
    with torch.no_grad():
        block.Q.normal_()
    seg, e = torch.randn(2, 3, P, N), torch.randn(2, 3, P, R)
    W = N // K
    weeks = seg[..., N - W * K:].reshape(2, 3, P, W, K)                        # D_w[p, k]
    M = torch.einsum("bcpwk,sw->bcpks", weeks, block.week_basis.weight) + block.week_basis.bias
    k_j = torch.arange(No) % K
    ref = torch.einsum("bcpr,bcpjs,rsj->bcpj", e, M[:, :, :, k_j], block.Q)
    torch.testing.assert_close(block(seg, e), ref)


def test_stage2_trains_only_branch():
    _, spex = make_pair()
    names = {n for n, p in spex.named_parameters() if any(p is q for q in spex.mix_parameters())}
    assert names and not any(n.startswith(("basis", "forecast")) for n in names)
    assert any(n.startswith("day_week") for n in names)


def test_recipes_are_valid():
    for name in ("ETTh1", "ETTm1", "Weather", "Electricity", "Traffic", "Panama", "HanoiLoad", "VNLoad"):
        recipe = load_recipe(f"configs/{name}.yaml")
        for h in recipe["horizons"]:
            stage1, stage2 = stage_configs(recipe, h, 2021)
            cfg = stage2("stage1.pt")
            assert stage1.model == "timebase" and cfg.model == "spex" and cfg.freeze_backbone
            assert cfg.week_days >= 2


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        TrainConfig(p1=1.0).validate()
    with pytest.raises(ValueError):
        TrainConfig(model="spex", freeze_backbone=True).validate()
