"""One training step of the offline drafter's chosen weight groups: AdamW on fp32, one batch at a time.

The step number is the count of steps already taken, from 0. The learning rate depends on nothing else: it rises
linearly to lr over warmup_steps and then follows a cosine that reaches 0 at step `steps`.
"""

import math
from typing import NamedTuple

import torch
from offline_drafter import OfflineDrafter
from training_batches import AnchorBatch
from training_loss import TV_WEIGHT, LossTerms, training_loss
from weight_groups import choose_groups

GRAD_CLIP = 1.0
BETAS = (0.9, 0.999)
EPS = 1e-8


class TrainSettings(NamedTuple):
    steps: int
    lr: float
    warmup_steps: int
    position_decay: float
    tv_weight: float = TV_WEIGHT


def learning_rate(*, step: int, settings: TrainSettings) -> float:
    if step < settings.warmup_steps:
        return settings.lr * (step + 1) / settings.warmup_steps
    progress = min((step - settings.warmup_steps) / max(settings.steps - settings.warmup_steps, 1), 1.0)
    return settings.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


class NonFiniteStep(RuntimeError):
    """A loss or gradient norm that is not finite; raised before the weights of that step change."""

    def __init__(self, *, step: int, what: str):
        super().__init__(f"step {step}: the {what} is not finite")
        self.step = step


class TrainingLoop:
    """Weights and optimizer state go in and out by cache name."""

    def __init__(self, *, drafter: OfflineDrafter, groups, settings: TrainSettings):
        self._drafter = drafter
        self._settings = settings
        self._params = choose_groups(drafter=drafter, groups=groups)
        self._optimizer = torch.optim.AdamW(
            list(self._params.values()), lr=settings.lr, betas=BETAS, eps=EPS, weight_decay=0.0
        )

    def run_step(self, *, batch: AnchorBatch, step: int) -> LossTerms:
        self._optimizer.zero_grad(set_to_none=True)
        # Exact key rows: the served FP8 store has no gradient.
        output = self._drafter(**batch.inputs, fp8_key_store=False)
        terms = training_loss(
            step_logits=output.step_logits,
            raw_confidence=output.raw_confidence,
            committed_tokens=batch.inputs["proposed_tokens"],
            sts_temperatures=batch.inputs["sts_temperatures"],
            has_sts=batch.has_sts,
            target_ids=batch.target_ids,
            target_logits=batch.target_logits,
            target_logsumexp=batch.target_logsumexp,
            mask=batch.mask,
            temperatures=batch.temperatures,
            position_decay=self._settings.position_decay,
            tv_weight=self._settings.tv_weight,
        )
        if not torch.isfinite(terms.total):
            raise NonFiniteStep(step=step, what="loss")
        terms.total.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(self._params.values()), GRAD_CLIP)
        if not torch.isfinite(norm):
            raise NonFiniteStep(step=step, what="gradient norm")
        for group in self._optimizer.param_groups:
            group["lr"] = learning_rate(step=step, settings=self._settings)
        self._optimizer.step()
        return LossTerms(*(term.detach() for term in terms))

    def weights(self) -> dict[str, torch.Tensor]:
        """CPU copies of the chosen tensors."""
        return {name: value.detach().to("cpu", copy=True) for name, value in self._params.items()}

    def optimizer_state(self) -> dict[str, dict[str, torch.Tensor]]:
        """CPU copies of AdamW's two moments and step count of every tensor that has been stepped."""
        state = self._optimizer.state
        return {
            name: {key: tensor.detach().to("cpu", copy=True) for key, tensor in state[value].items()}
            for name, value in self._params.items()
            if value in state
        }

    def restore(self, *, weights: dict, optimizer_state: dict) -> None:
        differing = sorted(set(weights) ^ set(self._params)) + sorted(set(optimizer_state) - set(self._params))
        if differing:
            raise ValueError(f"the saved tensors are not those of the chosen groups: {differing}")
        with torch.no_grad():
            for name, value in self._params.items():
                assert weights[name].shape == value.shape, name
                value.copy_(weights[name])
        self._optimizer.state.clear()
        for name, saved in optimizer_state.items():
            value = self._params[name]
            # AdamW keeps the step count on the CPU and the moments beside their parameter.
            self._optimizer.state[value] = {
                key: tensor.to("cpu" if key == "step" else value.device, copy=True) for key, tensor in saved.items()
            }
