"""Data augmentation (Step 3): axis permutation, sign inversion and time reversal.

Every orientation variant is a 3x3 matrix with exactly one +1 or -1 per row and
column. Multiplying a window by it reorders the axes and flips their signs,
without changing any value. Time reversal plays the window backwards; it is used
only for the classes in config.REVERSIBLE. Applied only to the training set, on
the fly.
"""
import itertools

import numpy as np
import torch

import config as C

ALL_PERMS = list(itertools.permutations(range(3)))          # 6 axis orders
ALL_SIGNS = list(itertools.product([1, -1], repeat=3))       # 8 sign combinations


def variant_matrices(rule: str) -> np.ndarray:
    """Matrices [K, 3, 3] for one rule ('all' = 48, 'none' = 1).
    The identity (no change) is always the first one."""
    if rule == "none":
        perms, signs = [(0, 1, 2)], [(1, 1, 1)]
    elif rule == "all":
        perms, signs = ALL_PERMS, ALL_SIGNS
    else:
        raise ValueError(f"unknown augmentation rule: {rule}")
    mats = []
    for p in perms:
        for s in signs:
            m = np.zeros((3, 3), np.float32)
            for new_axis, old_axis in enumerate(p):
                m[old_axis, new_axis] = s[new_axis]
            mats.append(m)
    return np.stack(mats)


def all_48() -> np.ndarray:
    """The 48 orientation variants, used for the robustness test of Step 6."""
    return variant_matrices("all")


class OnTheFlyAugmenter:
    """Gives each window of an augmented class one of its allowed variants at random."""

    def __init__(self, device, generator: torch.Generator | None = None):
        per_class = [variant_matrices(C.AUGMENT[lab]) for lab in C.LABELS]
        k_max = max(len(m) for m in per_class)
        table = np.zeros((len(C.LABELS), k_max, 3, 3), np.float32)
        for i, m in enumerate(per_class):
            table[i, :len(m)] = m
        self.table = torch.tensor(table, device=device)                     # [classes, K, 3, 3]
        self.count = torch.tensor([len(m) for m in per_class], device=device)  # variants per class
        self.reversible = torch.tensor([lab in C.REVERSIBLE for lab in C.LABELS], device=device)
        self.generator = generator

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: [B, WS, 3], y: [B]  ->  augmented x, same shape."""
        r = torch.rand(len(y), device=x.device, generator=self.generator)
        k = (r * self.count[y]).long()                 # random variant index for each window
        m = self.table[y, k]                           # [B, 3, 3]
        x = torch.bmm(x, m)
        # Time reversal: half of the windows of reversible classes are played backwards
        flip = self.reversible[y] & (torch.rand(len(y), device=x.device, generator=self.generator) < 0.5)
        return torch.where(flip[:, None, None], x.flip(1), x)


if __name__ == "__main__":
    # Quick self-check: counts and that every variant only moves / flips values
    for rule in ("all", "none"):
        m = variant_matrices(rule)
        assert len({mm.tobytes() for mm in m}) == len(m), "duplicate variants"
        print(f"{rule:5s}: {len(m)} variants")
    aug = OnTheFlyAugmenter("cpu", torch.Generator().manual_seed(0))
    x = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3).repeat(4000, 1, 1)
    y = torch.arange(4000) % len(C.LABELS)
    out = aug(x, y)
    rev = out[:, 0].abs().sum(1) > out[:, 1].abs().sum(1)   # first sample larger -> reversed
    for i, lab in enumerate(C.LABELS):
        print(f"{lab:9s} reversed in {rev[y == i].float().mean() * 100:4.1f} % of windows")
        assert (rev[y == i].any().item()) == (lab in C.REVERSIBLE)
    v = np.array([[100.0, 200.0, 1000.0]], np.float32)
    print("example (X, Y, Z) =", v[0], "->", (v @ all_48()[10])[0])
