"""Unit tests for the slim ADOPT optimizer (dicee/models/adopt.py)."""

import copy

import pytest
import torch

from dicee.models.adopt import ADOPT


def _reference(theta, grads, lr, betas, eps, wd, decouple, clip=lambda t: t ** 0.25):
    """Direct transcription of the ADOPT update rule."""
    b1, b2 = betas
    m = torch.zeros_like(theta)
    v = None
    for t, g in enumerate(grads):
        if wd and not decouple:
            g = g + wd * theta
        if v is None:
            v = g * g
            continue
        if wd and decouple:
            theta = theta - lr * wd * theta
        n = (g / torch.clamp(v.sqrt(), min=eps)).clamp(-clip(t), clip(t))
        m = b1 * m + (1 - b1) * n
        theta = theta - lr * m
        v = b2 * v + (1 - b2) * g * g
    return theta


@pytest.mark.parametrize("wd,decouple", [(0.0, False), (0.1, False), (0.1, True)])
def test_adopt_matches_update_rule(wd, decouple):
    torch.manual_seed(0)
    theta0 = torch.randn(4, 3)
    grads = [torch.randn(4, 3) * 5 for _ in range(6)]  # large enough for the clip to matter
    param = torch.nn.Parameter(theta0.clone())
    opt = ADOPT([param], lr=0.05, betas=(0.9, 0.99), eps=1e-6, weight_decay=wd, decouple=decouple)
    for g in grads:
        param.grad = g.clone()
        opt.step()
    expected = _reference(theta0, grads, 0.05, (0.9, 0.99), 1e-6, wd, decouple)
    assert torch.allclose(param.detach(), expected, atol=1e-6)


def test_adopt_first_step_only_initialises_second_moment():
    param = torch.nn.Parameter(torch.ones(3))
    opt = ADOPT([param], lr=0.1)
    param.grad = torch.full((3,), 2.0)
    opt.step()
    assert torch.equal(param.detach(), torch.ones(3))
    assert torch.equal(opt.state[param]["exp_avg_sq"], torch.full((3,), 4.0))


def test_adopt_resumes_from_state_with_tensor_step():
    """Checkpoints written by the previous (vendored) implementation store ``step`` as a tensor."""
    torch.manual_seed(0)
    a = torch.nn.Parameter(torch.randn(5))
    opt_a = ADOPT([a], lr=0.01)
    for _ in range(3):
        a.grad = torch.randn(5)
        opt_a.step()
    state = copy.deepcopy(opt_a.state_dict())  # as if saved to and loaded from disk
    state["state"][0]["step"] = torch.tensor(float(state["state"][0]["step"]))
    b = torch.nn.Parameter(a.detach().clone())
    opt_b = ADOPT([b], lr=0.01)
    opt_b.load_state_dict(state)
    g = torch.randn(5)
    a.grad, b.grad = g.clone(), g.clone()
    opt_a.step()
    opt_b.step()
    assert torch.allclose(a, b)
    assert opt_b.state[b]["step"] == 4


def test_optim_adopt_moves_parameters_with_kge_scale_gradients():
    """``--optim Adopt`` must not freeze when every gradient entry is far below 1e-6.

    A KvsAll BCE loss averaged over |E| labels gives gradients around 1e-10 at xavier init.
    With ADOPT's reference eps of 1e-6 the normalised gradient collapses to ~1e-4 and the
    model never leaves loss ln 2.
    """
    from dicee.models.base_model import OPTIMIZERS

    lr = 0.01
    param = torch.nn.Parameter(torch.zeros(8))
    opt = OPTIMIZERS["Adopt"]([param], lr, 0.0)
    for _ in range(11):  # step 0 only initialises the second moment
        param.grad = torch.full((8,), 1e-10)
        opt.step()
    # 10 real steps with a unit normalised gradient: |m| ramps to 1 - 0.9**10 ≈ 0.65, so the
    # total displacement is lr * sum_k (1 - 0.9**k) ≈ 0.041.
    assert torch.allclose(param.detach(), torch.full((8,), -0.0413), atol=1e-3)


def test_adopt_rejects_invalid_hyperparameters():
    p = [torch.nn.Parameter(torch.zeros(1))]
    with pytest.raises(ValueError):
        ADOPT(p, lr=-1.0)
    with pytest.raises(ValueError):
        ADOPT(p, betas=(0.9, 1.0))
