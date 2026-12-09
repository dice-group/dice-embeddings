"""KvsAll builds whole batches in ``__getitems__``; it must match per-sample ``__getitem__``."""

import numpy as np
import pytest
import torch

from dicee.dataset_classes import KvsAll


def _triples(seed: int = 0, num_entities: int = 50, num_relations: int = 4, n: int = 400) -> np.ndarray:
    rng = np.random.default_rng(seed)
    triples = np.stack([rng.integers(0, num_entities, n),
                        rng.integers(0, num_relations, n),
                        rng.integers(0, num_entities, n)], axis=1)
    return np.unique(triples, axis=0)


@pytest.mark.parametrize("form", ["EntityPrediction", "RelationPrediction"])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_getitems_equals_stacked_getitem(form, smoothing):
    dataset = KvsAll(_triples(), entity_idxs=range(50), relation_idxs=range(4), form=form,
                     label_smoothing_rate=smoothing)
    indices = [5, 0, len(dataset) - 1, 5, 17, -1]
    x, y = dataset.__getitems__(indices)
    expected = [dataset[i] for i in indices]
    assert torch.equal(x, torch.stack([e[0] for e in expected]))
    assert torch.equal(y, torch.stack([e[1] for e in expected]))
    assert y.dtype == torch.float32


@pytest.mark.parametrize("num_workers", [0, 2])
def test_dataloader_uses_batched_path_and_matches_per_sample(num_workers):
    dataset = KvsAll(_triples(), entity_idxs=range(50), relation_idxs=range(4), form="EntityPrediction")
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False,
                                         collate_fn=dataset.collate_fn, num_workers=num_workers)
    batches = list(loader)
    x = torch.cat([b[0] for b in batches])
    y = torch.cat([b[1] for b in batches])
    assert torch.equal(x, torch.stack([dataset[i][0] for i in range(len(dataset))]))
    assert torch.equal(y, torch.stack([dataset[i][1] for i in range(len(dataset))]))


def test_collate_still_accepts_list_of_samples():
    dataset = KvsAll(_triples(), entity_idxs=range(50), relation_idxs=range(4), form="EntityPrediction")
    x, y = dataset.collate_fn([dataset[0], dataset[1]])
    assert x.shape == (2, 2) and y.shape == (2, 50)
