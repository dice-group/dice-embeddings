import copy
import logging
import time
from typing import Any, Callable, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)


class _PreservedState:
    """Snapshot objects exposing ``state_dict``/``load_state_dict`` and restore them on exit."""

    def __init__(self, stateful: Sequence[Any]):
        self.stateful = list(stateful)
        self.snapshots: list = []

    def __enter__(self) -> "_PreservedState":
        self.snapshots = [copy.deepcopy(obj.state_dict()) for obj in self.stateful]
        return self

    def __exit__(self, *exc_info) -> None:
        for obj, snapshot in zip(self.stateful, self.snapshots):
            obj.load_state_dict(snapshot)
            zero_grad = getattr(obj, "zero_grad", None)
            if callable(zero_grad):
                zero_grad(set_to_none=True)


def find_good_batch_size(
    train_loader: torch.utils.data.DataLoader,
    training_step_fn: Callable,
    device,
    preserve_state: Optional[Sequence[Any]] = None,
) -> Tuple[int, Optional[float]]:
    """Find a batch size that uses GPU memory efficiently.

    Progressively increases batch size (with tunable delta) until GPU memory
    exceeds 90% or a CUDA OOM error is raised, then backs off to the last safe
    batch size.  Only supported on CUDA devices; returns the initial batch size
    unchanged on CPU.

    Args:
        train_loader: DataLoader wrapping the training dataset.
        training_step_fn: Callable[[batch], float] — runs one forward+backward
            pass and returns the scalar loss.  Each trainer passes its own
            implementation so this function stays trainer-agnostic.
        device: torch.device (or anything accepted by torch.device()) used to
            monitor GPU memory.
        preserve_state: Models and optimizers (anything with ``state_dict`` and
            ``load_state_dict``) that the probe steps update. They are restored
            after the search, so the probes do not train the model.

    Returns:
        (batch_size, runtime) where runtime is the wall-clock seconds of the
        last successful batch, or None when batch finding was skipped.
    """
    initial_batch_size = train_loader.batch_size
    training_dataset_size = len(train_loader.dataset)

    if initial_batch_size >= training_dataset_size:
        return training_dataset_size, None

    # Normalise device
    if not isinstance(device, torch.device):
        device = torch.device(device)

    if device.type != "cuda":
        logger.warning("Auto batch finding requires a CUDA device — skipping.")
        return initial_batch_size, None

    logger.info(f"Auto batch finding — training data points: {training_dataset_size}")

    def _try_increasing(batch_size: int, delta: int):
        """Increase batch_size until OOM or >90 % GPU memory, return history."""
        history = []
        try:
            while True:
                start = time.time()
                loader = torch.utils.data.DataLoader(
                    train_loader.dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=train_loader.num_workers,
                    collate_fn=train_loader.dataset.collate_fn,
                    pin_memory=False,
                    drop_last=False,
                    persistent_workers=False,
                )
                batch_loss = None
                for batch in loader:
                    batch_loss = training_step_fn(batch)
                    break

                free, total = torch.cuda.mem_get_info(device=device)
                pct_used = (total - free) / total
                rt = time.time() - start

                logger.info(
                    f"Batch Loss: {batch_loss:.4f}\t"
                    f"GPU Usage: {pct_used:.3f}\t"
                    f"Runtime: {rt:.3f}s\t"
                    f"Batch Size: {batch_size}"
                )

                # Stay below 90 % to avoid the illegal-memory-access bug:
                # https://github.com/pytorch/pytorch/issues/21819
                if pct_used > 0.9:
                    return history, False
                history.append((batch_size, rt))
                if batch_size < training_dataset_size:
                    batch_size += int(batch_size / delta)
                else:
                    return history, True

        except torch.OutOfMemoryError:
            gpu_mem = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
            logger.error(
                f"CUDA OOM at batch_size={batch_size} "
                f"({gpu_mem:.2f} GB total, {allocated:.2f} GB allocated)"
            )
            return history, False

    full_history = []
    batch_size = initial_batch_size
    batch_rt = None

    with _PreservedState(preserve_state or ()):
        for delta in range(1, 5):
            result, completed = _try_increasing(batch_size, delta=delta)
            full_history.extend(result)

            if completed:
                batch_size, batch_rt = full_history[-1]
            else:
                if not full_history:
                    raise RuntimeError("No batch size fits within the GPU memory limit")
                batch_size, batch_rt = full_history[-1]
                break

            if batch_size >= training_dataset_size:
                batch_size = training_dataset_size
                break

    return batch_size, batch_rt
