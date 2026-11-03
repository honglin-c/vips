"""
utils.py

Utility functions for implementing renderer.
"""

from jaxtyping import Float, Shaped
import torch

def homogenize_vector(
    v: Shaped[torch.Tensor, "*B 3"],
    x_w: float = 1.0,
) -> Shaped[torch.Tensor, "*B 4"]:
    """
    Homogenize the given 3D coordinates.
    """
    w = torch.full(
        v.shape[:-1] + (1,),
        x_w,
        dtype=v.dtype,
        device=v.device,
    )
    v = torch.cat([v, w], dim=-1)
    return v

def homogenize_matrix(
    mats: Shaped[torch.Tensor, "*B 3 4"],
) -> Shaped[torch.Tensor, "*B 4 4"]:
    """
    Homogenize the given 3x4 matrices.
    """
    ones = torch.zeros(
        mats.shape[:-2] + (1, 4),
        dtype=mats.dtype,
        device=mats.device,
    )
    ones[..., 0, 3] = 1.0
    mats = torch.cat([mats, ones], dim=-2)
    return mats

def compute_inverse_affine(
    mat: Float[torch.Tensor, "4 4"],
) -> Float[torch.Tensor, "4 4"]:
    """
    Computes the inverse of the given Affine transformation matrix.
    """
    rot = mat[:3, :3]
    trans = mat[:3, 3]

    inv_mat = torch.zeros_like(mat)
    inv_mat[3, 3] = 1.0
    inv_mat[:3, :3] = rot.t()
    inv_mat[:3, 3] = -rot.t() @ trans

    return inv_mat

def batch_inverse_affine(
    mat: Float[torch.Tensor, "B 4 4"],
) -> Float[torch.Tensor, "B 4 4"]:
    """
    Batched inverse of affine matrices (rotation + translation).
    """
    rot = mat[:, :3, :3]        # (B, 3, 3)
    trans = mat[:, :3, 3]       # (B, 3)

    inv_rot = rot.transpose(1, 2)            # (B, 3, 3)
    inv_trans = -torch.bmm(inv_rot, trans.unsqueeze(-1)).squeeze(-1)  # (B, 3)

    inv_mat = torch.zeros_like(mat)
    inv_mat[:, :3, :3] = inv_rot
    inv_mat[:, :3, 3] = inv_trans
    inv_mat[:, 3, 3] = 1.0

    return inv_mat