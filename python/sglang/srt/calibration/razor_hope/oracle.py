"""Offline reference. No hooks or mutations of the serving model."""
from itertools import combinations

import torch
from torch.nn import functional as F

PAIRS = tuple(combinations(range(7), 2))
DELETIONS = ((),) + tuple((i,) for i in range(6)) + PAIRS


def rank(logits, text_bias, image_bias, image, keep, temperature=1.0, width=8):
    if width not in (6, 8) or keep.dtype != torch.bool or keep.shape != logits.shape[-1:]:
        raise ValueError("invalid main-layer mask")
    if temperature <= 0 or keep.sum() < width or not torch.isfinite(logits).all():
        raise ValueError("invalid scores or insufficient survivors")
    scores = F.softplus(logits.float() / temperature).sqrt()
    bias = torch.where(image[:, None], image_bias.float(), text_bias.float())
    selection = (scores + bias).masked_fill(~keep, -torch.inf)
    ids = selection.argsort(dim=-1, descending=True, stable=True)[:, :width]
    return ids, scores.gather(1, ids)


def normalize(scores):
    return 1.5 * scores / (scores.sum(-1, keepdim=True) + 1e-20)


def alternatives(scores):
    slots = torch.tensor([[i for i in range(8) if i not in removed][:6]
                          for removed in DELETIONS], device=scores.device)
    weights = normalize(scores[:, slots])
    sparse = weights.new_zeros((*weights.shape[:2], 8))
    sparse.scatter_(2, slots.expand(len(scores), -1, -1), weights)
    return slots, weights, sparse


def losses(vectors, sparse, teacher=None, gram=False):
    v = vectors.float()
    w = sparse.float()
    if teacher is None:
        w = w - w[:, :1]
    if not gram:
        y = w @ v
        if teacher is not None:
            y = y - teacher[:, None].float()
        return y.square().sum(-1)
    result = ((w @ (v @ v.transpose(1, 2))) * w).sum(-1)
    if teacher is not None:
        target = teacher.float()
        cross = v @ target.unsqueeze(-1)
        result += target.square().sum(-1, keepdim=True) - 2 * (w @ cross).squeeze(-1)
    return result


def coefficients(ids, loss, experts=384):
    """CPU double sums. Column zero includes current damage for a nonempty parent."""
    ids = ids.cpu()
    loss = loss.double().cpu()
    delta = loss[:, 1:7] - loss[:, :1]
    singles = loss.new_zeros(experts)
    counts = ids.new_zeros(experts)
    active = ids[:, :6].flatten()
    singles.scatter_add_(0, active, delta.flatten())
    counts.scatter_add_(0, active, torch.ones_like(active))
    pairs = loss.new_zeros((experts, experts))
    support = ids.new_zeros((experts, experts))
    i, j = torch.tensor(PAIRS).T
    extended = F.pad(delta, (0, 1))
    interaction = loss[:, 7:] - loss[:, :1] - extended[:, i] - extended[:, j]
    keys = (ids[:, i].flatten(), ids[:, j].flatten())
    pairs.index_put_(keys, interaction.flatten(), accumulate=True)
    support.index_put_(keys, torch.ones_like(keys[0]), accumulate=True)
    return loss[:, 0].sum(), singles, pairs + pairs.T, counts, support + support.T


def solve(base, singles, pairs, energy, mixture, protected, steps):
    """Domain-major sums and fixed teacher energies, with forbidden IDs excluded."""
    if steps > (~protected).sum() or (energy <= 0).any():
        raise ValueError("infeasible budget or missing energy")
    chosen = []
    forbidden = protected.clone()
    costs = singles.clone()
    current = base.clone()
    for _ in range(steps):
        normalized = (current[:, None] + costs) / energy[:, None]
        objective = mixture @ normalized + 0.25 * normalized.amax(0)
        choice = int(objective.masked_fill(forbidden, torch.inf).argmin())
        forbidden[choice] = True
        chosen.append(choice)
        current += costs[:, choice]
        costs += pairs[:, :, choice]
    return chosen, current
