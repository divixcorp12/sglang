"""The input Hessians the export requantizes with, collected while the trained drafter runs over fit anchors.

A matrix's Hessian is the unnormalised x^T x of the rows it multiplies, [in, in] in float64. All-zero rows, which
padded context rows are, enter neither the Hessian nor the row count.
"""

from typing import Iterable, NamedTuple, Sequence

import torch
from torch.overrides import TorchFunctionMode
from training_batches import AnchorBatch, anchor_permutation

CALIBRATION_SEED = 0
# What `rows @ weight` and its spelled-out forms reach a torch function mode as.
_MATMULS = (torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__)


class CalibrationError(ValueError):
    pass


class InputHessian(NamedTuple):
    matrix: torch.Tensor
    rows: int


def calibration_indices(*, count: int, limit: int) -> list[int]:
    return anchor_permutation(count=count, seed=CALIBRATION_SEED, epoch=0)[:limit].tolist()


class _HessianCollector(TorchFunctionMode):
    """Add the left operand of every matmul by one of the weights [in, out] to that weight's Hessian."""

    def __init__(self, *, weights: dict[str, torch.Tensor]):
        super().__init__()
        self._names = {id(weight): name for name, weight in weights.items()}
        self.matrices = {
            name: weight.new_zeros((weight.shape[0], weight.shape[0]), dtype=torch.float64)
            for name, weight in weights.items()
        }
        self.rows = dict.fromkeys(weights, 0)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in _MATMULS:
            name = self._names.get(id(args[1]))
            if name is not None:
                self._add(name=name, inputs=args[0])
        return func(*args, **(kwargs or {}))

    def _add(self, *, name: str, inputs: torch.Tensor) -> None:
        rows = inputs.reshape(-1, inputs.shape[-1])
        rows = rows[(rows != 0).any(dim=-1)].double()
        self.matrices[name] += rows.T @ rows
        self.rows[name] += len(rows)


def collect_hessians(*, drafter, names: Sequence[str], batches: Iterable[AnchorBatch]) -> dict[str, InputHessian]:
    """The Hessian on the CPU of each named parameter of the drafter, over the forwards of the batches."""
    collector = _HessianCollector(weights={name: drafter.get_parameter(name) for name in names})
    with torch.no_grad():
        for batch in batches:
            with collector:
                drafter(**batch.inputs, fp8_key_store=True)

    empty = [name for name, rows in collector.rows.items() if not rows]
    if empty:
        raise CalibrationError(f"no calibration rows reached {', '.join(empty)}")
    return {name: InputHessian(matrix.cpu(), collector.rows[name]) for name, matrix in collector.matrices.items()}
