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

import numpy as np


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