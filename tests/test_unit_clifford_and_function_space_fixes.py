"""Regression tests for the Clifford and function-space models.

Covers:
- Keci/CKeci/DeCaL triple scores do not depend on the other triples in the batch (p > 0)
- Keci triple, KvsAll and KvsSample scores agree, including KvsSample with p > 0
- Keci.score returns one score per triple when p >= 2 or q >= 2
- CKeci keeps its dimension-scaling coefficients fixed
- KeciTransformer scores triples and samples with its transformer head
- DeCaL applies its coefficients when scoring triples, including with unused dimensions
- FMult saves its random sample points, so a reloaded model scores the same
- FMult/GFMult reject embedding sizes they cannot use
- LFMult1 triple scores do not depend on the rest of the batch and match the integral they approximate
- LFMult works with the default degree
"""

import numpy as np
import pytest
import torch

from dicee.config import Namespace
from dicee.models.clifford import CKeci, DeCaL, Keci, KeciTransformer
from dicee.models.function_space import FMult, GFMult, LFMult, LFMult1

TRIPLES = torch.tensor([[0, 0, 1], [1, 1, 2], [2, 2, 3], [4, 0, 6]])


def _args(**overrides) -> dict:
    args = vars(Namespace())
    args.update(num_entities=7, num_relations=3, embedding_dim=12)
    args.update(overrides)
    return args


def _model(cls, **overrides):
    torch.manual_seed(0)
    model = cls(_args(model=cls.__name__, **overrides)).eval()
    with torch.no_grad():  # coefficients start at zero; make every part of the score count
        for name in ("p_coefficients", "q_coefficients", "r_coefficients"):
            if hasattr(model, name):
                torch.nn.init.normal_(getattr(model, name).weight)
    return model


CLIFFORD_CASES = [(Keci, dict(p=p, q=q)) for p, q in [(1, 0), (2, 0), (0, 2), (1, 1), (2, 1)]] + \
                 [(CKeci, dict(p=2, q=1)),
                  (DeCaL, dict(p=1, q=1, r=1, embedding_dim=16)),
                  (DeCaL, dict(p=2, q=0, r=1, embedding_dim=16))]


@pytest.mark.parametrize("cls,kwargs", CLIFFORD_CASES)
def test_clifford_triple_scores_are_batch_independent(cls, kwargs):
    model = _model(cls, **kwargs)
    with torch.no_grad():
        batched = model.forward_triples(TRIPLES)
        single = torch.cat([model.forward_triples(TRIPLES[i:i + 1]) for i in range(len(TRIPLES))])
    assert torch.allclose(batched, single, atol=1e-5)


@pytest.mark.parametrize("cls,kwargs", CLIFFORD_CASES)
def test_clifford_triple_scores_match_k_vs_all(cls, kwargs):
    model = _model(cls, **kwargs)
    with torch.no_grad():
        k_vs_all = model.forward_k_vs_all(TRIPLES[:, :2])[torch.arange(len(TRIPLES)), TRIPLES[:, 2]]
        assert torch.allclose(model.forward_triples(TRIPLES), k_vs_all, atol=1e-5)


@pytest.mark.parametrize("p,q", [(1, 0), (2, 1), (0, 2)])
def test_keci_k_vs_sample_matches_k_vs_all(p, q):
    model = _model(Keci, p=p, q=q)
    targets = torch.tensor([[1, 3], [2, 0], [3, 6], [6, 5]])
    with torch.no_grad():
        sampled = model.forward_k_vs_sample(TRIPLES[:, :2], targets)
        expected = model.forward_k_vs_all(TRIPLES[:, :2]).gather(1, targets)
    assert torch.allclose(sampled, expected, atol=1e-5)


@pytest.mark.parametrize("p,q", [(2, 0), (0, 2), (2, 1)])
def test_keci_score_returns_one_score_per_triple(p, q):
    model = _model(Keci, p=p, q=q)
    with torch.no_grad():
        scores = model.score(*model.get_triple_representation(TRIPLES))
    assert scores.shape == (len(TRIPLES),)
    assert torch.allclose(scores, model.forward_triples(TRIPLES))


def test_ckeci_coefficients_are_not_trained():
    model = CKeci(_args(p=1, q=1))
    assert not model.p_coefficients.weight.requires_grad
    assert not model.q_coefficients.weight.requires_grad
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    model.forward_triples(TRIPLES).sum().backward()
    optimizer.step()
    assert torch.equal(model.p_coefficients.weight, torch.ones(1, 1))
    assert torch.equal(model.q_coefficients.weight, torch.ones(1, 1))


def test_keci_transformer_scores_use_transformer_head():
    model = _model(KeciTransformer, p=1, q=1, n_layer=1)
    targets = torch.tensor([[1, 3], [2, 0], [3, 6], [6, 5]])
    with torch.no_grad():
        k_vs_all = model.forward_k_vs_all(TRIPLES[:, :2])
        assert torch.allclose(model.forward_triples(TRIPLES), k_vs_all[torch.arange(len(TRIPLES)), TRIPLES[:, 2]])
        assert torch.allclose(model.forward_k_vs_sample(TRIPLES[:, :2], targets), k_vs_all.gather(1, targets))


def test_decal_triples_apply_coefficients():
    model = DeCaL(_args(p=1, q=1, r=1, embedding_dim=16))  # coefficients start at zero
    h, r, t = model.get_triple_representation(TRIPLES)
    re = model.re
    expected = torch.sum(h[:, :re] * r[:, :re] * t[:, :re], dim=1)  # only the scalar part remains
    assert torch.allclose(model.forward_triples(TRIPLES), expected, atol=1e-6)


def test_decal_non_divisible_embedding_dim_still_scores_consistently():
    # 10 / (1 + 1 + 1 + 1) leaves two dimensions unused; scoring paths must still agree.
    model = _model(DeCaL, p=1, q=1, r=1, embedding_dim=10)
    with torch.no_grad():
        k_vs_all = model.forward_k_vs_all(TRIPLES[:, :2])[torch.arange(len(TRIPLES)), TRIPLES[:, 2]]
        assert torch.allclose(model.forward_triples(TRIPLES), k_vs_all, atol=1e-5)


def test_fmult_reload_gives_same_scores():
    model = FMult(_args(embedding_dim=32)).eval()
    torch.manual_seed(123)  # a fresh model draws different sample points
    reloaded = FMult(_args(embedding_dim=32)).eval()
    reloaded.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(reloaded(TRIPLES), model(TRIPLES))


def test_fmult_loads_checkpoint_without_gamma():
    state = FMult(_args(embedding_dim=32)).state_dict()
    del state["gamma"]
    FMult(_args(embedding_dim=32)).load_state_dict(state, strict=True)


@pytest.mark.parametrize("cls", [FMult, GFMult])
def test_fmult_rejects_unusable_embedding_dim(cls):
    with pytest.raises(ValueError, match="2 \\* k \\* k"):
        cls(_args(embedding_dim=64))


def test_lfmult1_scores_are_batch_independent():
    model = LFMult1(_args(embedding_dim=6))
    with torch.no_grad():
        batched = model.forward_triples(TRIPLES)
        single = torch.cat([model.forward_triples(TRIPLES[i:i + 1]) for i in range(len(TRIPLES))])
    assert torch.allclose(batched, single, atol=1e-5)


def test_lfmult1_vtp_matches_numerical_integral():
    # f(x) = sum_k w_k e^{ikx}; vtp = Re<h, t> Re<r, 1> - Re<r, t> Re<h, 1>, with <f, g> = int_0^1 f conj(g) dx.
    model = LFMult1(_args(embedding_dim=5))
    torch.manual_seed(0)
    h, r, t = torch.randn(3, 1, 5, dtype=torch.float64)
    x = torch.linspace(0, 1, 20001, dtype=torch.float64)
    basis = torch.exp(1j * torch.arange(5, dtype=torch.float64)[:, None] * x)
    fh, fr, ft = h.to(basis.dtype) @ basis, r.to(basis.dtype) @ basis, t.to(basis.dtype) @ basis

    def inner(f, g):
        return torch.trapezoid(f * g.conj(), x).real

    one = torch.ones_like(fh)
    expected = inner(fh, ft) * inner(fr, one) - inner(fr, ft) * inner(fh, one)
    assert torch.allclose(model.vtp_score(h, r, t), expected, atol=1e-4)


def test_lfmult_default_degree_trains():
    args = _args(embedding_dim=8)
    args.pop("degree", None)
    model = LFMult(args)
    scores = model.forward_triples(TRIPLES)
    assert scores.shape == (len(TRIPLES),)
    scores.sum().backward()


def test_lfmult_rejects_degree_zero():
    with pytest.raises(ValueError, match="degree >= 1"):
        LFMult(_args(embedding_dim=8, degree=0))


def test_function_space_buffers_follow_model_device():
    model = LFMult(_args(embedding_dim=8)).to(torch.float64)
    assert model.x_values.dtype == torch.float64
    assert np.isclose(model.x_values[-1].item(), 1.0)
