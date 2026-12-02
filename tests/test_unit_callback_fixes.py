"""Regression tests for weight-averaging and periodic-evaluation callbacks.

The periodic evaluation test covers eval_model=None at the final epoch.

``EnsembleKGE(models)`` keeps the given model objects. SWA/EMA/TWA/AMWA used
that constructor to copy a running ensemble, so the "averaged" ensemble was the
running one and averaging was a no-op (AMWA also overwrote the running weights).
"""

from types import SimpleNamespace

import torch
from torch import nn

from dicee.models.ensemble import EnsembleKGE
from dicee.models.real import DistMult
from dicee.weight_averaging import EMA, SWA, clone_model

ARGS = dict(num_entities=6, num_relations=2, embedding_dim=4, optim="Adam", model="DistMult",
            scoring_technique="KvsAll", eval_every_n_epochs=0, eval_at_epochs=None)


def _cpu_ensemble(num_models: int = 2) -> EnsembleKGE:
    # The constructor places sub-models on cuda:i; build the same state on CPU.
    ensemble = object.__new__(EnsembleKGE)
    ensemble.models = nn.ModuleList(DistMult(dict(ARGS)) for _ in range(num_models))
    ensemble.optimizers = [m.configure_optimizers() for m in ensemble.models]
    ensemble.loss_history = []
    ensemble.name = "DistMult"
    ensemble.train_mode = True
    ensemble.args = ensemble.models[0].args
    return ensemble


def _perturb(ensemble: EnsembleKGE, value: float) -> None:
    with torch.no_grad():
        for p in ensemble.parameters():
            p.add_(value)


def test_clone_model_does_not_alias_ensemble():
    running = _cpu_ensemble()
    clone = clone_model(running)

    for original, copied in zip(running.models, clone.models):
        assert original is not copied
        for p, q in zip(original.parameters(), copied.parameters()):
            assert torch.equal(p, q) and p.data_ptr() != q.data_ptr()
    assert clone.optimizers == [] and len(running.optimizers) == 2
    assert all(getattr(m, "selected_optimizer", None) is None for m in clone.models)

    _perturb(clone, 1.0)
    assert not torch.equal(next(clone.models[0].parameters()), next(running.models[0].parameters()))


def _run_epochs(callback, ensemble: EnsembleKGE, epochs: int) -> list:
    trainer = SimpleNamespace(optimizers=None)
    snapshots = []
    for epoch in range(epochs):
        trainer.current_epoch = epoch
        callback.on_train_epoch_start(trainer, ensemble)
        _perturb(ensemble, 1.0)  # stand-in for an epoch of training
        snapshots.append(next(ensemble.models[0].parameters()).detach().clone())
        callback.on_train_epoch_end(trainer, ensemble)
    return snapshots


def test_swa_averages_ensemble_checkpoints():
    ensemble = _cpu_ensemble()
    swa = SWA(swa_start_epoch=0, max_epochs=3)

    snapshots = _run_epochs(swa, ensemble, epochs=3)

    averaged = next(swa.swa_model.models[0].parameters())
    assert torch.allclose(averaged, torch.stack(snapshots).mean(0))
    assert not torch.equal(averaged, next(ensemble.models[0].parameters()))


def test_ema_keeps_separate_ensemble_state():
    ensemble = _cpu_ensemble()
    ema = EMA(ema_start_epoch=0, decay=0.5, max_epochs=3)

    _run_epochs(ema, ensemble, epochs=3)

    assert not torch.equal(next(ema.ema_model.models[0].parameters()), next(ensemble.models[0].parameters()))


def test_periodic_eval_final_epoch_with_eval_model_none(tmp_path):
    from dicee.callbacks import PeriodicEvalCallback

    calls = []
    evaluator = SimpleNamespace(args=SimpleNamespace(eval_model=None))

    def fake_eval(**kwargs):
        calls.append(evaluator.args.eval_model)
        return {"Val": {"MRR": 0.5}}

    evaluator.eval = fake_eval
    trainer = SimpleNamespace(evaluator=evaluator, dataset=None, form_of_labelling="EntityPrediction")
    callback = PeriodicEvalCallback(str(tmp_path), max_epochs=1, eval_every_n_epoch=1,
                                    save_model_every_n_epoch=False)

    callback.on_train_epoch_end(trainer, DistMult(dict(ARGS)))

    assert calls == ["val_test"]
    assert evaluator.args.eval_model is None
