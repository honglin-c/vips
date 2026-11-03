# pose_frequency_balanced_sampler.py
#
# Updated PoseFrequencyBalancedSampler that uses:
#   - bone_length_weights_from_rest()
#   - pose_distance_bone_weighted()  (utility; not used in kNN path directly)
#   - pairwise_sqdist_bone_weighted_torch()  (optional utility; not required)
#
# Main idea:
#   We keep the kNN logic the same, but we factor pose "metric" construction into
#   reusable functions and build X via wj (bone-length weights).
#
# NOTE: Python 3.8 compatible (no `|` unions).

from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


# ============================================================
# Pose distance / weighting utilities (from previous message)
# ============================================================

def bone_length_weights_from_rest(
    joints_rest: np.ndarray,
    parents: np.ndarray,
    *,
    eps: float = 1e-8,
    normalize_mean_to_one: bool = True,
) -> np.ndarray:
    joints_rest = np.asarray(joints_rest, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    J = joints_rest.shape[0]
    if J < 2:
        return np.zeros((0,), dtype=np.float64)

    bone_len = np.zeros((J,), dtype=np.float64)
    for j in range(1, J):
        p = int(parents[j])
        if p < 0 or p >= J or p == j:
            bone_len[j] = 0.0
        else:
            bone_len[j] = float(np.linalg.norm(joints_rest[j] - joints_rest[p]))

    wj = bone_len[1:].copy()  # (J-1,)
    wj = np.maximum(wj, eps)

    if normalize_mean_to_one:
        wj = wj / (wj.mean() + eps)

    return wj


def pose_distance_bone_weighted(
    poses_a: np.ndarray,
    poses_b: np.ndarray,
    wj: np.ndarray,
    *,
    reduction: str = "l2",
    eps: float = 1e-12,
) -> np.ndarray:
    poses_a = np.asarray(poses_a, dtype=np.float64)
    poses_b = np.asarray(poses_b, dtype=np.float64)
    wj = np.asarray(wj, dtype=np.float64)

    if poses_a.ndim == 2:
        poses_a = poses_a[None, ...]
    if poses_b.ndim == 2:
        poses_b = poses_b[None, ...]
    assert poses_a.shape == poses_b.shape, f"Shape mismatch: {poses_a.shape} vs {poses_b.shape}"
    B, J, C = poses_a.shape
    assert C >= 3, f"Expected last dim >=3, got {C}"
    assert wj.shape[0] == max(0, J - 1), f"wj should be (J-1,), got {wj.shape} for J={J}"

    if J < 2:
        return np.zeros((B,), dtype=np.float64)

    da = poses_a[:, 1:, :3]
    db = poses_b[:, 1:, :3]
    diff = da - db

    sqrt_w = np.sqrt(np.maximum(wj, eps))[None, :, None]
    diff_w = diff * sqrt_w

    if reduction == "l2_sq":
        dist = np.sum(diff_w * diff_w, axis=(1, 2))
    elif reduction == "l2":
        dist = np.sqrt(np.sum(diff_w * diff_w, axis=(1, 2)) + eps)
    else:
        raise ValueError(f"Unknown reduction={reduction}")

    if dist.shape[0] == 1 and poses_a.shape[0] == 1:
        return dist[0]
    return dist


def pairwise_sqdist_bone_weighted_torch(
    X: torch.Tensor,
    *,
    wj: torch.Tensor,
    chunk_size: int = 2048,
    eps: float = 1e-12,
) -> torch.Tensor:
    assert X.ndim == 3 and X.shape[-1] >= 3, f"X should be (N,J,3+), got {tuple(X.shape)}"
    N, J, _ = X.shape
    assert wj.numel() == max(0, J - 1), f"wj should have J-1={J-1} elems, got {wj.numel()}"

    if J < 2:
        return torch.zeros((N, N), dtype=X.dtype, device=X.device)

    sqrt_w = torch.sqrt(torch.clamp(wj, min=eps)).to(dtype=X.dtype, device=X.device)
    feat = X[:, 1:, :3] * sqrt_w[None, :, None]
    F = feat.reshape(N, -1)

    x2 = (F * F).sum(dim=1, keepdim=True)
    out = torch.empty((N, N), dtype=X.dtype, device=X.device)

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        Fc = F[start:end]
        c2 = (Fc * Fc).sum(dim=1, keepdim=True)
        sq = c2 + x2.T - 2.0 * (Fc @ F.T)
        out[start:end] = torch.clamp(sq, min=0.0)

    return out


def build_pose_features_bone_weighted(
    poses_rootrel: np.ndarray,
    wj: np.ndarray,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Convert root-relative poses into weighted flattened features used by kNN.

    Args:
        poses_rootrel: (N,J,3) or (J,3) root-relative already
        wj: (J-1,) bone-length weights (joints 1..J-1)

    Returns:
        X: (N,(J-1)*3) float32 where:
            X[i] = flatten( pose[i,1:] * sqrt(wj) )
    """
    poses = np.asarray(poses_rootrel, dtype=np.float32)
    wj = np.asarray(wj, dtype=np.float64)

    if poses.ndim == 2:
        poses = poses[None, ...]
    assert poses.ndim == 3 and poses.shape[-1] >= 3, f"poses must be (N,J,3+), got {poses.shape}"
    N, J, _ = poses.shape
    assert wj.shape[0] == max(0, J - 1), f"wj should be (J-1,), got {wj.shape} for J={J}"

    if J < 2:
        return np.zeros((N, 0), dtype=np.float32)

    sqrt_w = np.sqrt(np.maximum(wj, eps)).astype(np.float32)  # (J-1,)
    feat = poses[:, 1:, :3] * sqrt_w[None, :, None]          # (N,J-1,3)
    return feat.reshape(N, -1).astype(np.float32, copy=False)