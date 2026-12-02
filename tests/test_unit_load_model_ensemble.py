"""Regression tests for static_funcs.load_model_ensemble.

Covers:
- directories matching ``model*`` (e.g. ``models_n_epochs/`` from periodic evaluation) are skipped
- every floating-point tensor is averaged, not only keys containing ``weight``
"""

import os

import pytest
import torch

from dicee.config import Namespace
from dicee.executer import Execute
from dicee.static_funcs import load_model_ensemble


@pytest.fixture(scope="module")
def experiment_dir(tmp_path_factory):
    args = Namespace()
    args.dataset_dir = "KGs/UMLS"
    args.model = "DistMult"
    args.normalization = "LayerNorm"  # adds bias tensors to the state dict
    args.num_epochs = 1
    args.embedding_dim = 8
    args.trainer = "torchCPUTrainer"
    args.scoring_technique = "KvsAll"
    args.eval_model = "None"
    args.path_to_store_single_run = str(tmp_path_factory.mktemp("ensemble") / "run")
    Execute(args).start()
    return args.path_to_store_single_run


def test_load_model_ensemble_averages_all_float_tensors(experiment_dir):
    base = torch.load(os.path.join(experiment_dir, "model.pt"))
    shifted = {k: v + 2.0 if torch.is_floating_point(v) else v for k, v in base.items()}
    torch.save(shifted, os.path.join(experiment_dir, "model_at_2_epoch.pt"))
    os.makedirs(os.path.join(experiment_dir, "models_n_epochs"), exist_ok=True)

    model, (entity_to_idx, relation_to_idx) = load_model_ensemble(experiment_dir)

    bias_keys = [k for k in base if k.endswith("bias")]
    assert bias_keys, "expected LayerNorm bias parameters"
    for key, value in model.state_dict().items():
        assert torch.allclose(value, base[key] + 1.0), key
    assert all(isinstance(name, str) for name in entity_to_idx)
    assert len(relation_to_idx) > 0
