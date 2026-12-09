"""Regression tests for trainer, dataset and model-interface fixes.

Covers:
- auto batch finding restores model and optimizer state after its probe steps
- the native trainer clears per-step losses at each epoch end
- TriplePredictionDataset rejects entity indices equal to num_entities
- relation-prediction evaluation runs without autograd
- BaseKGE.forward raises on unsupported input shapes
- BaseKGE.get_embeddings returns detached tensors
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dicee.dataset_classes import TriplePredictionDataset
from dicee.dataset_classes._label_based import KvsAll
from dicee.evaluation import Evaluator
from dicee.models.real import DistMult
from dicee.trainer.auto_batch_finder import _PreservedState, find_good_batch_size
from dicee.trainer.torch_trainer import TorchTrainer


def _args(**overrides) -> dict:
    args = dict(num_entities=10, num_relations=4, embedding_dim=8, optim="Adam", lr=0.1,
                learning_rate=0.1, scoring_technique="KvsAll", model="DistMult", normalization=None)
    args.update(overrides)
    return args


def _kvsall_loader(batch_size: int = 4) -> torch.utils.data.DataLoader:
    triples = np.array([[h, h % 4, (h + 1) % 10] for h in range(10)])
    dataset = KvsAll(triples, entity_idxs=dict.fromkeys(range(10)), relation_idxs=dict.fromkeys(range(4)),
                     form="EntityPrediction")
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=dataset.collate_fn)


def _step(model, optimizer, batch) -> float:
    x, y = batch
    x, y = x.to(model.device), y.to(model.device)
    optimizer.zero_grad()
    loss = model.loss_function(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


def test_preserved_state_restores_model_and_optimizer():
    model = DistMult(_args())
    optimizer = model.configure_optimizers()
    batch = next(iter(_kvsall_loader()))
    _step(model, optimizer, batch)  # populate optimizer state
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    steps = optimizer.state_dict()["state"][0]["step"].clone()

    with _PreservedState([model, optimizer]):
        for _ in range(3):
            _step(model, optimizer, batch)

    for key, value in model.state_dict().items():
        assert torch.equal(value, weights[key]), key
    assert torch.equal(optimizer.state_dict()["state"][0]["step"], steps)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="auto batch finding only probes on CUDA")
def test_find_good_batch_size_does_not_train_model():
    model = DistMult(_args()).to("cuda")
    optimizer = model.configure_optimizers()
    loader = _kvsall_loader(batch_size=2)
    weights = {k: v.clone() for k, v in model.state_dict().items()}

    find_good_batch_size(loader, lambda batch: _step(model, optimizer, batch), device="cuda",
                         preserve_state=[model, optimizer])

    for key, value in model.state_dict().items():
        assert torch.equal(value, weights[key]), key
    assert optimizer.state_dict()["state"] == {}


def test_native_trainer_clears_step_losses_each_epoch():
    args = SimpleNamespace(random_seed=0, gpus=None, max_epochs=3, gradient_accumulation_steps=1,
                           auto_batch_finding=False)
    model = DistMult(_args())
    loader = _kvsall_loader()

    TorchTrainer(args, callbacks=[]).fit(model, train_dataloaders=loader)

    assert model.training_step_outputs == []
    assert len(model.loss_history) == 3


def test_triple_prediction_dataset_rejects_out_of_range_entity():
    triples = np.array([[0, 0, 1], [1, 0, 3]])
    TriplePredictionDataset(triples, num_entities=4, num_relations=1)
    with pytest.raises(ValueError, match="out of range"):
        TriplePredictionDataset(triples, num_entities=3, num_relations=1)


def test_relation_prediction_eval_runs_without_grad(tmp_path):
    model = DistMult(_args(num_relations=4))
    grad_enabled = []
    original = model.forward_k_vs_all

    def recording_forward_k_vs_all(x):
        grad_enabled.append(torch.is_grad_enabled())
        return original(x=x)

    model.forward_k_vs_all = recording_forward_k_vs_all
    triples = np.array([[0, 1, 2], [3, 2, 1]])
    evaluator = Evaluator(SimpleNamespace(batch_size=8, random_seed=0, full_storage_path=str(tmp_path)))
    evaluator.ee_vocab = {(0, 2): [1], (3, 1): [2]}

    evaluator.evaluate_lp_k_vs_all(model, triples, form_of_labelling="RelationPrediction")

    assert grad_enabled == [False]


def test_forward_rejects_unsupported_shape():
    with pytest.raises(ValueError, match="Unsupported input shape"):
        DistMult(_args())(torch.zeros(2, 4, dtype=torch.long))


def test_get_embeddings_returns_detached_tensors():
    entity, relation = DistMult(_args()).get_embeddings()
    assert isinstance(entity, torch.Tensor) and not entity.requires_grad
    assert entity.shape == (10, 8) and relation.shape == (4, 8)
