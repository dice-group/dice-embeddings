"""CLI/config defaults (optimizer, embedding init) and every ``--optim`` choice.

The CLI used to default to ``Adopt`` while ``dicee.config.Namespace`` defaults to
``Adam``, so ``dicee ...`` and ``Execute(Namespace())`` trained different models.
``--optim`` choices come from ``OPTIMIZERS``; ``Adopt`` stays available as an opt-in.
"""

import pytest
import torch

from dicee.config import Namespace
from dicee.models.base_model import OPTIMIZERS
from dicee.models.real import DistMult
from dicee.scripts.run import get_default_arguments


def test_cli_optimizer_default_matches_config():
    assert get_default_arguments([]).optim == Namespace().optim == "Adam"


def test_cli_batch_size_default_matches_config():
    # The CLI defaulted to 32 while Namespace defaults to 1024, which made CLI
    # KvsAll runs on large KGs roughly 30x slower per epoch.
    assert get_default_arguments([]).batch_size == Namespace().batch_size == 1024


def test_cli_rejects_unknown_optimizer():
    with pytest.raises(SystemExit):
        get_default_arguments(["--optim", "NotAnOptimizer"])


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_every_optimizer_is_accepted_and_updates_the_model(name):
    assert get_default_arguments(["--optim", name]).optim == name
    torch.manual_seed(0)
    args = vars(Namespace())
    args.update(num_entities=5, num_relations=2, embedding_dim=8, optim=name, lr=0.01, weight_decay=0.01)
    model = DistMult(args)
    optimizer = model.configure_optimizers()
    assert optimizer.defaults["weight_decay"] == 0.01
    before = [p.detach().clone() for p in model.parameters()]
    x = torch.tensor([[0, 0, 1], [2, 1, 3]])
    for _ in range(2):  # some optimizers (e.g. ASGD averaging) only move after the first step
        optimizer.zero_grad()
        model.loss(model.forward_triples(x), torch.ones(2)).backward()
        optimizer.step()
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


def test_unknown_optimizer_raises():
    args = vars(Namespace())
    args.update(num_entities=5, num_relations=2, embedding_dim=8, optim="NotAnOptimizer")
    with pytest.raises(KeyError, match="NotAnOptimizer is not found"):
        DistMult(args).configure_optimizers()


def test_cli_init_default_matches_config():
    assert get_default_arguments([]).init_param == Namespace().init_param == "xavier_normal"


@pytest.mark.parametrize("init_param,expect_xavier", [("xavier_normal", True), (None, False), ("None", False)])
def test_init_param_controls_embedding_init(init_param, expect_xavier):
    torch.manual_seed(0)
    args = vars(Namespace())
    args.update(num_entities=500, num_relations=10, embedding_dim=32, init_param=init_param)
    std = DistMult(args).entity_embeddings.weight.std().item()
    # xavier_normal_ on a (500, 32) table has std sqrt(2 / 532) ~= 0.06; nn.Embedding's default is N(0, 1).
    assert (std < 0.2) == expect_xavier


def test_cli_init_none_opt_out_is_normalised():
    from dicee.static_preprocess_funcs import preprocesses_input_args

    args = get_default_arguments(["--init_param", "None", "--dataset_dir", "KGs/UMLS"])
    assert preprocesses_input_args(args).init_param is None
