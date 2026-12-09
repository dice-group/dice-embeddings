"""ADOPT optimizer (Taniguchi et al., 2024, "ADOPT: Modified Adam Can Converge with Any β2 with the Optimal Rate").

ADOPT differs from Adam in two places: the gradient is normalised by the *previous*
second-moment estimate before it enters the momentum, and the normalised gradient is
clipped by ``clip_lambda(step)``. The first step only initialises the second moment.

    v_0 = g_0²
    m_t = β1 m_{t-1} + (1 - β1) clip(g_t / max(√v_{t-1}, ε), clip_lambda(t))
    θ_t = θ_{t-1} - lr m_t
    v_t = β2 v_{t-1} + (1 - β2) g_t²

This is a minimal re-implementation of https://github.com/iShohei220/adopt using only the
public ``torch.optim.Optimizer`` API. It computes the same update as the reference
single-tensor and multi-tensor paths; fused/capturable/differentiable modes are not provided.
"""

from typing import Callable, Iterable, Optional, Tuple, Union

import torch
from torch import Tensor

__all__ = ["ADOPT"]


def _default_clip(step: int) -> float:
    return step ** 0.25


class ADOPT(torch.optim.Optimizer):
    """ADOPT optimizer.

    Args:
        params: Iterable of parameters or parameter groups to optimise.
        lr: Learning rate.
        betas: Coefficients ``(β1, β2)`` for the first and second moment estimates.
        eps: Lower bound on ``√v`` when normalising the gradient.
        clip_lambda: Maps the step count to the clipping threshold of the normalised
            gradient. ``None`` disables clipping.
        weight_decay: Weight decay coefficient.
        decouple: If True, apply decoupled (AdamW-style) weight decay instead of adding
            ``weight_decay * param`` to the gradient.
        maximize: Maximise the objective instead of minimising it.
    """

    def __init__(self, params: Iterable, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.9999),
                 eps: float = 1e-6, clip_lambda: Optional[Callable[[int], float]] = _default_clip,
                 weight_decay: float = 0.0, decouple: bool = False, *, maximize: bool = False) -> None:
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        self.clip_lambda = clip_lambda
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      decouple=decouple, maximize=maximize))

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Union[float, Tensor]]] = None) -> Optional[Union[float, Tensor]]:
        """Perform a single optimisation step.

        Args:
            closure: Optional callable that re-evaluates the model and returns the loss.

        Returns:
            The loss returned by ``closure``, or None.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("ADOPT does not support sparse gradients")
                grad = -param.grad if group["maximize"] else param.grad
                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                step = int(state["step"])  # older checkpoints store the step as a tensor
                exp_avg, exp_avg_sq, p = state["exp_avg"], state["exp_avg_sq"], param

                if wd != 0 and not group["decouple"]:
                    grad = grad.add(p, alpha=wd)
                if torch.is_complex(p):
                    grad, exp_avg, exp_avg_sq, p = (torch.view_as_real(t) for t in (grad, exp_avg, exp_avg_sq, p))

                if step == 0:
                    exp_avg_sq.addcmul_(grad, grad)
                    state["step"] = 1
                    continue

                if wd != 0 and group["decouple"]:
                    p.add_(p, alpha=-lr * wd)
                normed_grad = grad.div(torch.clamp(exp_avg_sq.sqrt(), min=eps))
                if self.clip_lambda is not None:
                    clip = self.clip_lambda(step)
                    normed_grad.clamp_(-clip, clip)
                exp_avg.lerp_(normed_grad, 1 - beta1)
                p.add_(exp_avg, alpha=-lr)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                state["step"] = step + 1
        return loss
