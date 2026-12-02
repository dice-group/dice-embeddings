"""Regression tests for label smoothing and dataset seeding.

Covers:
- datasets do not smooth targets when ``loss_fn`` already smooths them
- AggregatedLSandLR receives label_smoothing_rate and label_relaxation_alpha
- negative-sampling dataset constructors leave the global RNGs untouched
- FixedNegSampleDataset negatives are reproducible from its own seed
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dicee.dataset_classes import FixedNegSampleDataset, TriplePredictionDataset
from dicee.dataset_classes._negative_sampling import GroupedNegativeSamplingDataset
from dicee.losses.custom_losses import SELF_SMOOTHING_LOSSES, AggregatedLSandLR, dataset_label_smoothing_rate
from dicee.models.real import DistMult
from dicee.trainer.dice_trainer import DICE_Trainer

TRIPLES = np.array([[0, 0, 1], [1, 1, 2], [2, 0, 3], [3, 1, 0]])


@pytest.mark.parametrize("loss_fn", sorted(SELF_SMOOTHING_LOSSES))
def test_self_smoothing_losses_get_hard_dataset_labels(loss_fn):
    assert dataset_label_smoothing_rate(loss_fn, 0.1) == 0.0


@pytest.mark.parametrize("loss_fn", [None, "LRLoss", "BCELoss", "WeightedBCELoss"])
def test_other_losses_keep_dataset_smoothing(loss_fn):
    assert dataset_label_smoothing_rate(loss_fn, 0.1) == 0.1


def test_dice_trainer_uses_dataset_smoothing_rule():
    trainer = SimpleNamespace(args=SimpleNamespace(loss_fn="LS", label_smoothing_rate=0.2))
    assert DICE_Trainer._dataset_label_smoothing_rate(trainer) == 0.0
    trainer.args.loss_fn = None
    assert DICE_Trainer._dataset_label_smoothing_rate(trainer) == 0.2


def test_aggregated_ls_and_lr_uses_configured_rates():
    model = DistMult(dict(num_entities=5, num_relations=2, embedding_dim=4, optim="Adam", model="DistMult",
                          scoring_technique="KvsAll", loss_fn="AggregatedLSandLR",
                          label_smoothing_rate=0.3, label_relaxation_alpha=0.2))
    assert isinstance(model.loss, AggregatedLSandLR)
    assert (model.loss.smoothness_ratio, model.loss.alpha) == (0.3, 0.2)


def _global_draws():
    return torch.rand(3), np.random.rand(3)


@pytest.mark.parametrize("make_dataset", [
    lambda: TriplePredictionDataset(TRIPLES, num_entities=4, num_relations=2, seed=7),
    lambda: GroupedNegativeSamplingDataset(train_set=TRIPLES, num_entities=4, num_relations=2,
                                           neg_sample_ratio=2, seed=7),
    lambda: FixedNegSampleDataset(TRIPLES, num_entities=4, num_relations=2, seed=7),
])
def test_dataset_construction_leaves_global_rng_untouched(make_dataset):
    torch.manual_seed(0)
    np.random.seed(0)
    expected_torch, expected_np = _global_draws()

    torch.manual_seed(0)
    np.random.seed(0)
    make_dataset()
    actual_torch, actual_np = _global_draws()

    assert torch.equal(actual_torch, expected_torch)
    assert np.array_equal(actual_np, expected_np)


def test_fixed_neg_sample_reproducible_from_seed():
    first = FixedNegSampleDataset(TRIPLES, num_entities=4, num_relations=2, neg_sample_ratio=3, seed=11)
    torch.manual_seed(123)  # unrelated global state must not matter
    second = FixedNegSampleDataset(TRIPLES, num_entities=4, num_relations=2, neg_sample_ratio=3, seed=11)
    assert torch.equal(first.train_set, second.train_set)
    assert torch.equal(first.labels, second.labels)
