"""Data augmentation (Step 3): orientation changes and time reversal.

Orientation, for the classes with rule "all" in config.AUGMENT:
  1. one of the 48 axis variants: a 3x3 matrix with exactly one +1 or -1 per row
     and column, which reorders the axes and flips their signs;
  2. then, if config.RANDOM_ROTATION, a random 3D rotation (any axis, any angle),
     so that tilted positions are covered too, not only "gravity along one axis".
Time reversal plays the window backwards; only for the classes in config.REVERSIBLE.
Applied only to the training set, on the fly.

Windows are [B, WS, 4]: X, Y, Z and real (1) / filled (0). Only X, Y, Z are turned, and
filled samples are set back to the fill value afterwards, so they always look the same
as in live use.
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


def rotate_windows(X: np.ndarray, m: np.ndarray, fill_g: np.ndarray) -> np.ndarray:
    """Apply one 3x3 matrix to the real X, Y, Z of windows [N, WS, 4]; filled samples keep fill_g."""
    real = X[..., 3:] > 0.5
    xyz = np.where(real, X[..., :3] @ m, fill_g.astype(np.float32))
    return np.concatenate([xyz, X[..., 3:]], -1)


class OnTheFlyAugmenter:
    """Gives each training window a random allowed orientation and, where allowed,
    a random time reversal."""

    def __init__(self, device, fill_g, generator: torch.Generator | None = None):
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
        self.fill = torch.tensor(np.asarray(fill_g, np.float32), device=device)   # [3], in g
        self.generator = generator

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: [B, WS, 4], y: [B]  ->  augmented x, same shape."""
        g, dev = self.generator, x.device
        k = (torch.rand(len(y), device=dev, generator=g) * self.count[y]).long()
        m = self.table[y, k]                                      # axis variant [B, 3, 3]
        rot = random_rotations(len(y), dev, g)
        m = torch.where(self.rotate[y][:, None, None], torch.bmm(m, rot), m)
        real = x[..., 3:] > 0.5
        xyz = torch.where(real, torch.bmm(x[..., :3], m), self.fill)
        x = torch.cat([xyz, x[..., 3:]], -1)
        # Time reversal: half of the windows of reversible classes are played backwards
        flip = self.reversible[y] & (torch.rand(len(y), device=dev, generator=g) < 0.5)
        return torch.where(flip[:, None, None], x.flip(1), x)


def rotated_validation(X: np.ndarray, y: np.ndarray, fill_g) -> tuple[np.ndarray, np.ndarray]:
    """VAL_ROTATIONS copies of the validation windows, each window in a fixed random
    orientation (same kind as in training, no time reversal). Always the same for the
    same data (fixed seed), so every epoch and every model is judged on the same set."""
    gen = torch.Generator().manual_seed(C.VAL_ROTATION_SEED)
    aug = OnTheFlyAugmenter("cpu", fill_g, gen)
    aug.reversible[:] = False
    Xt, yt = torch.tensor(X), torch.tensor(y)
    copies = [aug(Xt, yt).numpy() for _ in range(C.VAL_ROTATIONS)] if len(y) else [X]
    return np.concatenate(copies), np.tile(y, len(copies))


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

    # Magnitudes must survive augmentation; reversal must only touch reversible classes
    gen = torch.Generator().manual_seed(0)
    fill = np.array([0.1, -0.2, 0.9], np.float32)
    aug = OnTheFlyAugmenter("cpu", fill, gen)
    n = 5000
    x = torch.randn(n, 6, 3) * torch.arange(1, 7).view(1, 6, 1)   # sample i has a larger size than i-1
    x = torch.cat([x, torch.ones(n, 6, 1)], -1)                   # all real
    y = torch.arange(n) % len(C.LABELS)
    out = aug(x, y)
    mag_in, mag_out = x[..., :3].norm(dim=2), out[..., :3].norm(dim=2)
    rev = torch.isclose(mag_out, mag_in.flip(1), atol=1e-4).all(1) & ~torch.isclose(mag_out, mag_in, atol=1e-4).all(1)
    assert torch.allclose(mag_out.sort(1).values, mag_in.sort(1).values, atol=1e-4)
    for i, lab in enumerate(C.LABELS):
        sel = y == i
        print(f"{lab:9s} reversed in {rev[sel].float().mean() * 100:4.1f} % of windows")
        assert rev[sel].any().item() == (lab in C.REVERSIBLE)
    print("magnitudes preserved")
    # Filled samples (flag 0) must come out as exactly the fill value
    x[:, 2, 3] = 0
    x[:, 2, :3] = torch.tensor(fill)
    out = aug(x, y)
    filled = out[..., 3] == 0
    assert torch.allclose(out[filled][:, :3], torch.tensor(fill).expand(n, 3))
    assert filled.sum(1).eq(1).all()
    print("filled samples keep the fill value")
