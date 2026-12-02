"""Regression tests for core bugs in model construction, evaluation and inference.

Covers:
- hidden_dropout uses hidden_dropout_rate, not input_dropout_rate
- an unknown init_param falls back to identity init without breaking the optimizer
- the Adopt optimizer receives weight_decay
- normalization="None" (the config default) is accepted when building a model directly
- Evaluator.eval_with_data supports FixedNegSample and AllvsAll
- filtered ranking does not depend on the removed NumPy 2 alias ``np.Inf``
- KGE.predict_topk restricts missing-tail and missing-relation predictions to ``within``
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dicee.config import Namespace
from dicee.evaluation import Evaluator
from dicee.evaluation._filtering import compute_filtered_rank, compute_filtered_rank_batch
from dicee.executer import Execute
from dicee.knowledge_graph_embeddings import KGE
from dicee.models.base_model import IdentityClass
from dicee.models.real import DistMult


def _args(**overrides) -> dict:
    args = dict(num_entities=10, num_relations=4, embedding_dim=8, optim="Adam",
                scoring_technique="KvsAll", model="DistMult", normalization=None)
    args.update(overrides)
    return args


def test_hidden_dropout_uses_hidden_dropout_rate():
    model = DistMult(_args(input_dropout_rate=0.1, hidden_dropout_rate=0.5))
    assert model.hidden_dropout.p == 0.5
    assert model.input_dp_ent_real.p == 0.1


def test_unknown_init_param_keeps_optimizer():
    model = DistMult(_args(init_param="he_normal"))
    assert model.optimizer_name == "Adam"
    assert model.param_init is IdentityClass
    assert isinstance(model.configure_optimizers(), torch.optim.Adam)


def test_adopt_receives_weight_decay():
    model = DistMult(_args(optim="Adopt", weight_decay=0.1))
    assert model.configure_optimizers().defaults["weight_decay"] == 0.1


def test_normalization_string_none_is_accepted():
    model = DistMult(_args(normalization="None"))
    assert isinstance(model.normalize_head_entity_embeddings, IdentityClass)


@pytest.mark.parametrize("scoring_technique", ["FixedNegSample", "AllvsAll"])
def test_eval_with_data_supports_scoring_technique(tmp_path, scoring_technique):
    triples = np.array([[0, 0, 1], [1, 1, 2], [2, 0, 3]])
    er_vocab, re_vocab, ee_vocab = {}, {}, {}
    for h, r, t in triples.tolist():
        er_vocab.setdefault((h, r), []).append(t)
        re_vocab.setdefault((r, t), []).append(h)
        ee_vocab.setdefault((h, t), []).append(r)
    dataset = SimpleNamespace(er_vocab=er_vocab, re_vocab=re_vocab, ee_vocab=ee_vocab,
                              num_entities=10, num_relations=4, func_triple_to_bpe_representation=None)
    args = SimpleNamespace(scoring_technique=scoring_technique, full_storage_path=str(tmp_path),
                           batch_size=2, eval_model="test", random_seed=0)
    model = DistMult(_args(scoring_technique=scoring_technique))

    report = Evaluator(args).eval_with_data(dataset, model, triples, "EntityPrediction")

    assert 0.0 < report["MRR"] <= 1.0


def test_filtered_rank_without_numpy_inf_alias(monkeypatch):
    # NumPy 2 removed np.Inf; some imported libraries re-add it as a side effect.
    monkeypatch.delattr(np, "Inf", raising=False)
    predictions = torch.tensor([0.1, 0.9, 0.5, 0.3])
    assert compute_filtered_rank(predictions, target_idx=2, filter_indices=[1, 2]) == 1
    assert compute_filtered_rank_batch(predictions[None], torch.tensor([2]), [[1, 2]]) == [1]


@pytest.fixture(scope="module")
def umls_distmult(tmp_path_factory):
    args = Namespace()
    args.dataset_dir = "KGs/UMLS"
    args.model = "DistMult"
    args.num_epochs = 1
    args.embedding_dim = 16
    args.trainer = "torchCPUTrainer"
    args.scoring_technique = "KvsAll"
    args.eval_model = "None"
    args.path_to_store_single_run = str(tmp_path_factory.mktemp("umls") / "run")
    Execute(args).start()
    return KGE(path=args.path_to_store_single_run)


def test_predict_topk_tail_within_non_bpe(umls_distmult):
    model = umls_distmult
    entities = list(model.entity_to_idx)
    relation = list(model.relation_to_idx)[0]
    head, within = entities[0], entities[1:4]

    results = model.predict_topk(h=[head], r=[relation], within=within, topk=3)

    predicted = [entity for entity, _ in results[0]]
    assert sorted(predicted) == sorted(within)
    scores = torch.sigmoid(model.predict(h=[head], r=[relation], logits=True))
    expected = {e: scores[model.entity_to_idx[e]].item() for e in within}
    for entity, score in results[0]:
        assert score == pytest.approx(expected[entity], abs=1e-6)


def test_predict_tail_within_returns_only_within_scores(umls_distmult):
    model = umls_distmult
    entities = list(model.entity_to_idx)
    relation = list(model.relation_to_idx)[0]

    scores = model.predict(h=[entities[0]], r=[relation], within=entities[1:4], logits=True)

    assert scores.shape == (3,)


def test_predict_topk_relation_within(umls_distmult):
    model = umls_distmult
    entities = list(model.entity_to_idx)
    within = list(model.relation_to_idx)[2:5]

    results = model.predict_topk(h=[entities[0]], t=[entities[1]], within=within, topk=3)

    assert sorted(r for r, _ in results[0]) == sorted(within)
    all_scores = torch.sigmoid(model.predict(h=[entities[0]], t=[entities[1]], logits=True))
    for relation, score in results[0]:
        assert score == pytest.approx(all_scores[model.relation_to_idx[relation]].item(), abs=1e-6)
