"""Data augmentation (Step 3): orientation changes and time reversal.

A window has 4 channels per sample: X, Y, Z (in g) and dt (time since the
previous packet, in s). Augmentation only changes X, Y, Z and the order of the
samples; dt is never changed, only kept in step with the samples.

Orientation, for the classes with rule "all" in config.AUGMENT:
  1. one of the 48 axis variants: a 3x3 matrix with exactly one +1 or -1 per row
     and column, which reorders the axes and flips their signs;
  2. then, if config.RANDOM_ROTATION, a random 3D rotation (any axis, any angle),
     so that tilted positions are covered too, not only "gravity along one axis".
Time reversal plays the window backwards; only for the classes in config.REVERSIBLE.
Applied only to the training set, on the fly.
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
    """The 48 axis variants."""
    return variant_matrices("all")


def random_rotations(n: int, device="cpu", generator: torch.Generator | None = None) -> torch.Tensor:
    """n random 3D rotation matrices [n, 3, 3], uniformly spread over all orientations
    (from random unit quaternions)."""
    q = torch.randn(n, 4, device=device, generator=generator)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1),
    ], 1)


def rotate_windows(X: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply one 3x3 matrix to the X, Y, Z channels of windows [N, WS, 4]; dt unchanged."""
    out = X.copy()
    out[..., :3] = X[..., :3] @ m
    return out


def reverse_windows(x: torch.Tensor) -> torch.Tensor:
    """Play windows [B, WS, 4] backwards. dt is kept consistent: the reversed window's
    dt[i] is the gap between its samples i-1 and i, and its first dt is 0."""
    xyz = x[..., :3].flip(1)
    dt = torch.roll(x[..., 3:].flip(1), shifts=1, dims=1)   # [0, dt_n-1, ..., dt_1]
    return torch.cat([xyz, dt], dim=2)


class OnTheFlyAugmenter:
    """Gives each training window a random allowed orientation and, where allowed,
    a random time reversal."""

    def __init__(self, device, generator: torch.Generator | None = None):
        per_class = [variant_matrices(C.AUGMENT[lab]) for lab in C.LABELS]
        k_max = max(len(m) for m in per_class)
        table = np.zeros((len(C.LABELS), k_max, 3, 3), np.float32)
        for i, m in enumerate(per_class):
            table[i, :len(m)] = m
        self.table = torch.tensor(table, device=device)                     # [classes, K, 3, 3]
        self.count = torch.tensor([len(m) for m in per_class], device=device)  # variants per class
        self.rotate = torch.tensor([C.RANDOM_ROTATION and C.AUGMENT[lab] == "all" for lab in C.LABELS],
                                   device=device)
        self.reversible = torch.tensor([lab in C.REVERSIBLE for lab in C.LABELS], device=device)
        self.generator = generator

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: [B, WS, 4], y: [B]  ->  augmented x, same shape."""
        g, dev = self.generator, x.device
        k = (torch.rand(len(y), device=dev, generator=g) * self.count[y]).long()
        m = self.table[y, k]                                      # axis variant [B, 3, 3]
        rot = random_rotations(len(y), dev, g)
        m = torch.where(self.rotate[y][:, None, None], torch.bmm(m, rot), m)
        x = torch.cat([torch.bmm(x[..., :3], m), x[..., 3:]], dim=2)
        # Time reversal: half of the windows of reversible classes are played backwards
        flip = self.reversible[y] & (torch.rand(len(y), device=dev, generator=g) < 0.5)
        return torch.where(flip[:, None, None], reverse_windows(x), x)


if __name__ == "__main__":
    # Quick self-check
    for rule in ("all", "none"):
        m = variant_matrices(rule)
        assert len({mm.tobytes() for mm in m}) == len(m), "duplicate variants"
        print(f"{rule:5s}: {len(m)} axis variants")
    r = random_rotations(1000)
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand(1000, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(r), torch.ones(1000), atol=1e-5)
    print("random rotations: orthonormal, determinant 1")

    # Magnitude and dt must survive augmentation; reversal must only touch reversible classes
    gen = torch.Generator().manual_seed(0)
    aug = OnTheFlyAugmenter("cpu", gen)
    n = 5000
    xyz = torch.randn(n, 6, 3)
    dt = torch.cat([torch.zeros(n, 1, 1), torch.rand(n, 5, 1)], 1)
    x = torch.cat([xyz, dt], 2)
    y = torch.arange(n) % len(C.LABELS)
    out = aug(x, y)
    assert torch.allclose(out[..., :3].norm(dim=2).sort(1).values, xyz.norm(dim=2).sort(1).values, atol=1e-4)
    rev = ~torch.isclose(out[:, 1, 3], dt[:, 1, 0])           # dt order changed -> reversed
    for i, lab in enumerate(C.LABELS):
        sel = y == i
        print(f"{lab:9s} reversed in {rev[sel].float().mean() * 100:4.1f} % of windows")
        assert rev[sel].any().item() == (lab in C.REVERSIBLE)
    back = reverse_windows(reverse_windows(x))
    assert torch.allclose(back, x), "reversing twice must give the original window"
    print("magnitudes and dt preserved; double reversal is the identity")
