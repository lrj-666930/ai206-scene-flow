"""CPU-testable protocol helpers. No GT is used by sampling or control."""
import math
import numpy as np


def spatial_sample(points, maximum, seed, cell_size=2.):
    """One or more random representatives in each XY cell, density-corrected.

    Each point's inclusion probability is k_cell/n_cell. Thus weighted sampled
    mean is an unbiased estimate of full point mean for a fixed prediction.
    The sample is fixed through the coarse phase, not refreshed each iteration.
    """
    points = np.asarray(points)
    if len(points) == 0 or maximum <= 0:
        raise ValueError('Nonempty points and positive maximum required')
    n = len(points)
    if n <= maximum:
        return np.arange(n), np.full(n, 1./n), dict(cell_size=cell_size, cells=0)
    while True:
        _, cells = np.unique(np.floor(points[:, :2]/cell_size), axis=0, return_inverse=True)
        counts = np.bincount(cells)
        if len(counts) <= maximum:
            break
        cell_size *= 2
    k = np.ones(len(counts), dtype=int)
    # Allocate remaining representatives proportionally to unsampled density.
    room = counts-1
    quota = (maximum-len(counts))*room/room.sum()
    k += np.floor(quota).astype(int)
    remaining = maximum-int(k.sum())
    order = np.argsort(-(quota-np.floor(quota)), kind='stable')
    k[order[:remaining]] += 1
    rng = np.random.default_rng(seed)
    chosen, weights = [], []
    order = np.argsort(cells, kind='stable')
    offset = 0
    for count, take in zip(counts, k):
        members = order[offset:offset+count]
        selected = rng.choice(members, int(take), replace=False)
        chosen.extend(selected.tolist())
        weights.extend([float(count)/(int(take)*n)]*int(take))
        offset += int(count)
    selected = np.asarray(chosen, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(selected)
    return selected[order], weights[order], dict(cell_size=cell_size, cells=len(counts))


class M1State:
    """Configurable commitments; the default remains the exact 160-step M1."""
    def __init__(self, cap=500, first_steps=160, later_steps=None):
        self.deadline = self.last_check = 0
        self.base_stop = None
        self.cap = cap
        self.first_steps = first_steps
        self.later_steps = first_steps if later_steps is None else later_steps
        for window in [self.first_steps, self.later_steps]:
            if not isinstance(window, int) or window <= 0 or window % 20:
                raise ValueError('Commitment windows must be positive multiples of 20')
        self.continuations = self.last_window = 0

    def observe(self, step, early_stop):
        if early_stop and self.base_stop is None:
            self.base_stop = step
        due = (early_stop and self.deadline == 0) or (
            self.deadline > 0 and step >= self.last_check+20)
        if not due:
            return 'none'
        self.last_check = step
        return 'history' if step < self.deadline else 'decide'

    def decide(self, step, predicted_long_gain, threshold=.05):
        keep = bool(predicted_long_gain > threshold and step < self.cap)
        self.last_window = 0
        if keep:
            self.last_window = self.first_steps if self.continuations == 0 else self.later_steps
            self.deadline = min(self.cap, step+self.last_window)
            self.continuations += 1
        return keep


def failure_flags(original, long, candidate, success=.2, gain=.1, damage=.02):
    recoverable = original > success and long <= success and original-long >= gain
    return dict(recoverable=recoverable,
                rescued=bool(recoverable and candidate <= success and original-candidate >= gain),
                original_success=bool(original <= success),
                damaged=bool(candidate > original+damage))


def finite_mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None
