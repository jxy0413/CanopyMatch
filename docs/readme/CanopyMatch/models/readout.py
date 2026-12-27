"""Transition labels from the change and ordered semantic predictions."""
import torch
from torch.nn import functional as F


def _canopy_status(x):
    # T1 annotates canopy status only. Sum the three non-tree class
    # probabilities by marginalizing their logits before the state softmax.
    return torch.stack((x[:, :3].logsumexp(1), x[:, 3]), 1)


def _pair(x, y, keep):
    """Masked CE and batch Lovasz-Softmax averaged over present classes."""
    logits = x.permute(0, 2, 3, 1)[keep]
    labels = y[keep]
    if not len(logits):
        return logits.sum(), logits.sum()
    ce = F.cross_entropy(logits, labels)
    p = logits.softmax(1)
    losses, support = [], []
    for c in range(p.shape[1]):
        gt = (labels == c).float()
        errors, order = (gt - p[:, c]).abs().sort(descending=True)
        fg = gt[order]
        n = fg.sum()
        j = 1. - (n - fg.cumsum(0)) / (n + (1. - fg).cumsum(0)).clamp_min(1)
        w = torch.cat([j[:1], j[1:] - j[:-1]])
        support.append(n > 0)
        losses.append((errors * w).sum())
    flags = torch.stack(support)
    return ce, (torch.stack(losses) * flags).sum() / flags.sum().clamp_min(1)


def _unpack(outputs, num_classes):
    if num_classes not in (3, 5):
        raise ValueError("Expected a 3- or 5-class task")
    change, before, after = [x.float() for x in outputs]
    expected = 4 if num_classes == 5 else 3
    if change.shape[1] != 2 or before.shape[1] != expected or before.shape != after.shape:
        raise ValueError(f"Unexpected head dimensions for {num_classes} target classes")
    return change, before, after


def objective(outputs, y, num_classes):
    """Supervise endpoints on changes and encourage agreement on background."""
    cd, a, b = _unpack(outputs, num_classes)
    # FineTree-CD's unresolved loss (254) has no valid five-class target.
    valid = (y != 255) & (y != 254)
    changed = valid & (y > 0)
    if num_classes == 5:
        a = _canopy_status(a)
        status = _canopy_status(b)
        first = (y != 4).long()
        last = (y.long() - 1).clamp(0, 3)
    else:
        # Channels 1 and 2 of the public endpoint heads encode non-tree and tree.
        status = b
        first = 1 + (y == 1).long()
        last = 1 + (y == 2).long()
    cc, lc = _pair(cd, changed.long(), valid)
    ca, la = _pair(a, first, changed)
    cb, lb = _pair(b, last, changed)
    mse = (a.softmax(1) - status.softmax(1)).square().mean(1)
    sim = (mse * (y == 0)).sum() / valid.sum().clamp_min(1)
    return cc + .5 * (ca + cb + .5 * sim) + .75 * (lc + .5 * (la + lb))


@torch.no_grad()
def predict(outputs, num_classes):
    """Decode a BHW integer mask, using strict comparisons for the change gate."""
    cd, a, b = _unpack(outputs, num_classes)
    if num_classes == 3:
        gain = a[:, 1] + b[:, 2] > a[:, 2] + b[:, 1]
        return cd.argmax(1) * (1 + gain.long())
    before = _canopy_status(a)
    loss = before[:, 1:2] + b[:, :3]
    gain = before[:, 0:1] + b[:, 3:4]
    label = torch.cat((loss, gain), 1).argmax(1) + 1
    return torch.where(cd[:, 1] > cd[:, 0], label, 0)
