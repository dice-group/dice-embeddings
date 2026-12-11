"""Regression tests for shared-default, swallowed-error and gradient-tracking fixes."""
from types import SimpleNamespace

import pytest
import torch

from dicee.abstracts import BaseInteractiveTrainKGE
from dicee.config import Namespace
from dicee.dataset_classes._literal import LiteralDataset
from dicee.models.real import CoKE, CoKEConfig


def _args(**overrides) -> dict:
    args = vars(Namespace())
    args.update(num_entities=7, num_relations=3, embedding_dim=16)
    args.update(overrides)
    return args


def test_coke_does_not_share_or_mutate_its_config() -> None:
    small = CoKE(_args(embedding_dim=16))
    large = CoKE(_args(embedding_dim=32, num_entities=11))
    assert small.config is not large.config
    assert (small.config.n_embd, small.config.vocab_size) == (16, 10)
    assert (large.config.n_embd, large.config.vocab_size) == (32, 14)


def test_coke_leaves_a_caller_supplied_config_untouched() -> None:
    config = CoKEConfig()
    before = (config.n_embd, config.vocab_size)
    model = CoKE(_args(), config=config)
    assert (config.n_embd, config.vocab_size) == before
    assert model.config.n_embd == 16


@pytest.mark.parametrize("sep", [",", "\t"])
def test_literal_loader_reads_comma_and_tab_files(tmp_path, sep: str) -> None:
    path = tmp_path / "literals.txt"
    path.write_text(sep.join(["a", "age", "3.5"]) + "\n" + sep.join(["b", "age", "4.0"]) + "\n")
    df = LiteralDataset.load_and_validate_literal_data(str(path), loader_backend="pandas")
    assert list(df.columns) == ["head", "attribute", "value"]
    assert df["value"].tolist() == [3.5, 4.0]


def test_literal_loader_rejects_files_without_three_columns(tmp_path) -> None:
    path = tmp_path / "literals.txt"
    path.write_text("a,age\nb,age\n")
    with pytest.raises(ValueError, match="expected 3"):
        LiteralDataset.load_and_validate_literal_data(str(path), loader_backend="pandas")


def test_avg_batch_loss_is_a_float_mean_over_batches_without_grad() -> None:
    grad_enabled = []

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            grad_enabled.append(torch.is_grad_enabled())
            return x * self.w

        def loss(self, pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return (pred - y).abs().mean()

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.zeros(4)), batch_size=2
    )
    fake_self = SimpleNamespace(model=Model())
    avg = BaseInteractiveTrainKGE._avg_batch_loss(fake_self, loader)
    assert isinstance(avg, float)
    assert avg == pytest.approx((1.5 + 3.5) / 2)  # mean of the two batch means, not divided by #samples
    assert grad_enabled == [False, False]


def test_train_literals_rejects_an_invalid_device() -> None:
    """An invalid device string used to fall back to CPU/GPU silently; it must now raise."""
    fake_self = SimpleNamespace()
    with pytest.raises(RuntimeError):
        BaseInteractiveTrainKGE.train_literals(fake_self, train_file_path="unused", device="not-a-device")

