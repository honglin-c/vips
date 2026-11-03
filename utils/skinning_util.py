import os
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from data_loaders.truebones.truebones_utils.motion_process import convert_ric_to_xyz_torch, recover_from_bvh_ric_torch


def global_lbs_batched_masked_dq_chain(
    vertices_rest, joints_rest, joints_deformed,
    joints_mask, parents,
    skinning_weights,
    skinning_joints_indices=None,
    skinning_joints_mask=None,
    vertices_mask=None
):
    """
    Dual-Quaternion skinning with full forward-kinematic global transforms.
    Uses your build_local_frames_batched() that returns (B,J,3,3).

    Each joint's global transform is accumulated through the chain:
        G_j = G_parent @ [R_j | t_j]
    where t_j = joint_j - joint_parent.

    The per-vertex blended transform is computed using dual quaternion blending.
    """
    B, V_max, _ = vertices_rest.shape
    J_full = joints_rest.shape[1]

    # -------------------------------------------------
    # 1. Build local rotations from your helper
    # -------------------------------------------------
    rest_local_R = build_local_frames_batched(joints_rest, parents)      # (B,J,3,3)
    def_local_R  = build_local_frames_batched_twist_stable(joints_deformed, parents, rest_local_R)  # (B,J,3,3)

    # -------------------------------------------------
    # 2. Compute local translations manually (relative to parent)
    # -------------------------------------------------
    rest_local_t = torch.zeros_like(joints_rest)
    def_local_t  = torch.zeros_like(joints_deformed)
    for j in range(J_full):
        p = parents[j]
        if p == -1:
            rest_local_t[:, j] = joints_rest[:, j]
            def_local_t[:, j]  = joints_deformed[:, j]
        else:
            rest_local_t[:, j] = joints_rest[:, j] - joints_rest[:, p]
            def_local_t[:, j]  = joints_deformed[:, j] - joints_deformed[:, p]

    # -------------------------------------------------
    # 3. Propagate global transforms through the chain (FK)
    # -------------------------------------------------
    global_R = torch.zeros_like(def_local_R)
    global_t = torch.zeros_like(def_local_t)

    for j in range(J_full):
        p = parents[j]
        if p == -1:
            global_R[:, j] = def_local_R[:, j]
            global_t[:, j] = def_local_t[:, j]
        else:
            global_R[:, j] = torch.matmul(global_R[:, p], def_local_R[:, j])
            global_t[:, j] = torch.matmul(global_R[:, p], def_local_t[:, j].unsqueeze(-1)).squeeze(-1) + global_t[:, p]

    if joints_mask is not None:
        m = joints_mask.unsqueeze(-1).float()
        global_R = global_R * m.unsqueeze(-1)
        global_t = global_t * m

    # -------------------------------------------------
    # 4. Convert global transforms to dual quaternions
    # -------------------------------------------------
    q_r = matrix_to_quaternion(global_R)                       # (B,J,4)
    q_t = torch.cat([torch.zeros_like(global_t[..., :1]), global_t], dim=-1)
    q_d = 0.5 * quaternion_multiply(q_t, q_r)
    dq = torch.cat([q_r, q_d], dim=-1)                         # (B,J,8)

    # -------------------------------------------------
    # 5. Scatter weights into full joint space
    # -------------------------------------------------
    skinning_weights_full = torch.zeros(
        (B, V_max, J_full),
        dtype=vertices_rest.dtype,
        device=vertices_rest.device
    )
    if skinning_joints_mask is not None:
        mask_expand = skinning_joints_mask[:, None, :].float()
        valid_w = skinning_weights * mask_expand
        skinning_weights_full.scatter_(
            2,
            skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
            valid_w
        )
    else:
        if skinning_joints_indices is not None:
            skinning_weights_full.scatter_(
                2,
                skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
                skinning_weights
            )
        else:
            skinning_weights_full = skinning_weights

    # -------------------------------------------------
    # 6. Blend global dual quaternions
    # -------------------------------------------------
    w = skinning_weights_full.unsqueeze(-1)
    dq_blend = (w * dq.unsqueeze(1)).sum(dim=2)                 # (B,V,8)
    q_r_blend = F.normalize(dq_blend[..., :4], dim=-1)
    q_d_blend = dq_blend[..., 4:]
    q_norm = q_r_blend.norm(dim=-1, keepdim=True)
    q_r_blend = q_r_blend / (q_norm + 1e-8)
    q_d_blend = q_d_blend / (q_norm + 1e-8)
    dot = (q_r_blend * q_d_blend).sum(-1, keepdim=True)
    q_d_blend = q_d_blend - q_r_blend * dot

    # -------------------------------------------------
    # 7. Apply blended transform to vertices
    # -------------------------------------------------
    vq = torch.cat([torch.zeros_like(vertices_rest[..., :1]), vertices_rest], dim=-1)
    q_r_conj = torch.cat([q_r_blend[..., :1], -q_r_blend[..., 1:]], dim=-1)
    rotated = quaternion_multiply(quaternion_multiply(q_r_blend, vq), q_r_conj)[..., 1:]
    trans = 2 * quaternion_multiply(q_d_blend, q_r_conj)[..., 1:]
    vertices_deformed = rotated + trans

    if vertices_mask is not None:
        vertices_deformed = vertices_deformed * vertices_mask.unsqueeze(-1)

    return vertices_deformed

def build_local_frames_batched_twist_stable(joints, parents, rest_frames):
    """
    Twist-stable local frame construction.
    Keeps per-bone roll consistent using rest frame x-axis projection.
    Args:
        joints: (B,J,3)
        parents: (B,J)
        rest_frames: (B,J,3,3)  # from rest pose, cached once
    Returns:
        frames: (B,J,3,3)
    """
    B, J, _ = joints.shape
    device, dtype = joints.device, joints.dtype

    # Safe parent gather
    safe_parents = parents.clone()
    safe_parents[safe_parents < 0] = 0
    parent_pos = torch.gather(joints, 1, safe_parents[:, :, None].expand(-1, -1, 3))

    # Bone direction
    z = joints - parent_pos
    z = F.normalize(z, dim=-1)
    root_mask = (parents == -1).unsqueeze(-1)
    z = torch.where(root_mask, torch.tensor([0., 0., 1.], device=device, dtype=dtype), z)

    # --- Use rest frame’s x-axis projected to maintain twist consistency ---
    x_rest = rest_frames[..., 0]        # (B,J,3)
    x_proj = x_rest - (x_rest * z).sum(-1, keepdim=True) * z
    x = F.normalize(x_proj, dim=-1)
    y = torch.cross(z, x, dim=-1)

    frames = torch.stack([x, y, z], dim=-1)
    return frames

def frame_based_lbs_batched_masked_dq_centered(
    vertices_rest, joints_rest, joints_deformed,
    joints_mask, parents,
    skinning_weights,
    skinning_joints_indices=None,
    skinning_joints_mask=None,
    vertices_mask=None
):
    """
    Dual-Quaternion skinning with vertex-centered blending.
    Each vertex is expressed relative to its weighted rest joint center
    to reduce translation drift (Option C).
    """
    B, V_max, _ = vertices_rest.shape
    J_full = joints_rest.shape[1]

    # -------------------------------------------------
    # 1. Local rotations and dual quaternions per joint
    # -------------------------------------------------
    rest_frames = build_local_frames_batched(joints_rest, parents)    # (B,J,3,3)
    # def_frames  = build_local_frames_batched(joints_deformed, parents)
    def_frames  = build_local_frames_batched_twist_stable(joints_deformed, parents, rest_frames)
    R_j = torch.matmul(def_frames, rest_frames.transpose(-2, -1))     # (B,J,3,3)

    if joints_mask is not None:
        m = joints_mask.unsqueeze(-1).unsqueeze(-1).float()
        R_j = R_j * m
        joints_rest     = joints_rest     * joints_mask.unsqueeze(-1)
        joints_deformed = joints_deformed * joints_mask.unsqueeze(-1)

    q_r = matrix_to_quaternion(R_j)                                   # (B,J,4)
    t   = joints_deformed - joints_rest                               # world-space translation
    q_t = torch.cat([torch.zeros_like(t[..., :1]), t], dim=-1)
    q_d = 0.5 * quaternion_multiply(q_t, q_r)
    dq  = torch.cat([q_r, q_d], dim=-1)                               # (B,J,8)

    # -------------------------------------------------
    # 2. Scatter weights into full joint space
    # -------------------------------------------------
    skinning_weights_full = torch.zeros((B, V_max, J_full),
                                        dtype=vertices_rest.dtype,
                                        device=vertices_rest.device)
    if skinning_joints_mask is not None:
        mask_expand = skinning_joints_mask[:, None, :].float()
        valid_w = skinning_weights * mask_expand
        skinning_weights_full.scatter_(
            dim=2,
            index=skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
            src=valid_w
        )
    else:
        if skinning_joints_indices is not None:
            skinning_weights_full.scatter_(
                dim=2,
                index=skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
                src=skinning_weights
            )
        else:
            skinning_weights_full = skinning_weights

    # -------------------------------------------------
    # 3. Compute per-vertex weighted rest-joint center
    # -------------------------------------------------
    center = torch.sum(
        skinning_weights_full.unsqueeze(-1) * joints_rest[:, None, :, :],
        dim=2
    )  # (B,V,3)
    v_local = vertices_rest - center                                   # center the vertex

    # -------------------------------------------------
    # 4. Blend dual quaternions
    # -------------------------------------------------
    w = skinning_weights_full.unsqueeze(-1)
    dq_blend = (w * dq.unsqueeze(1)).sum(dim=2)                        # (B,V,8)
    q_r_blend = F.normalize(dq_blend[..., :4], dim=-1)
    q_d_blend = dq_blend[..., 4:]
    q_norm = q_r_blend.norm(dim=-1, keepdim=True)
    q_r_blend = q_r_blend / (q_norm + 1e-8)
    q_d_blend = q_d_blend / (q_norm + 1e-8)
    # remove residual translation bias
    dot = (q_r_blend * q_d_blend).sum(-1, keepdim=True)
    q_d_blend = q_d_blend - q_r_blend * dot

    # -------------------------------------------------
    # 5. Apply blended DQ to centered vertex
    # -------------------------------------------------
    vq = torch.cat([torch.zeros_like(v_local[..., :1]), v_local], dim=-1)
    q_r_conj = torch.cat([q_r_blend[..., :1], -q_r_blend[..., 1:]], dim=-1)
    rotated = quaternion_multiply(quaternion_multiply(q_r_blend, vq), q_r_conj)[..., 1:]
    trans = 2 * quaternion_multiply(q_d_blend, q_r_conj)[..., 1:]
    vertices_deformed = rotated + trans + center                       # re-add center offset

    # -------------------------------------------------
    # 6. Mask invalid vertices
    # -------------------------------------------------
    if vertices_mask is not None:
        vertices_deformed = vertices_deformed * vertices_mask.unsqueeze(-1)

    return vertices_deformed

def matrix_to_quaternion(R):
    """
    Convert rotation matrices (B, J, 3, 3) to quaternions (B, J, 4)
    """
    B, J = R.shape[:2]
    qw = torch.sqrt(torch.clamp(1.0 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2], min=1e-8)) / 2
    qx = (R[..., 2, 1] - R[..., 1, 2]) / (4 * qw + 1e-8)
    qy = (R[..., 0, 2] - R[..., 2, 0]) / (4 * qw + 1e-8)
    qz = (R[..., 1, 0] - R[..., 0, 1]) / (4 * qw + 1e-8)
    q = torch.stack([qw, qx, qy, qz], dim=-1)
    return F.normalize(q, dim=-1)

def quaternion_to_matrix(q):
    """
    Convert normalized quaternions (B, J, 4) to rotation matrices (B, J, 3, 3)
    """
    qw, qx, qy, qz = q.unbind(-1)
    R = torch.stack([
        1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw),
        2*(qx*qy + qz*qw),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw),
        2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx**2 + qy**2)
    ], dim=-1).reshape(q.shape[:-1] + (3,3))
    return R

def quaternion_multiply(q1, q2):
    """Multiply two quaternions (…,4) elementwise"""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], dim=-1)

def frame_based_lbs_batched_masked_dq(
    vertices_rest, joints_rest, joints_deformed,
    joints_mask, parents,
    skinning_weights,
    skinning_joints_indices=None,
    skinning_joints_mask=None,
    vertices_mask=None
):
    """
    Dual-Quaternion version of frame-based LBS with masks.
    """
    B, V_max, _ = vertices_rest.shape
    J_full = joints_rest.shape[1]

    # ----- Step 1: local rotations (3×3) -----
    rest_frames = build_local_frames_batched(joints_rest, parents)    # (B, J, 3, 3)
    def_frames  = build_local_frames_batched(joints_deformed, parents)
    rest_inv = rest_frames.transpose(-2, -1)
    R_j = torch.matmul(def_frames, rest_inv)                          # (B, J, 3, 3)

    if joints_mask is not None:
        m = joints_mask.unsqueeze(-1).unsqueeze(-1).float()
        R_j = R_j * m
        joints_rest = joints_rest * joints_mask.unsqueeze(-1)
        joints_deformed = joints_deformed * joints_mask.unsqueeze(-1)

    # ----- Step 2: convert to dual quaternions -----
    q_r = matrix_to_quaternion(R_j)                                   # rotation quaternion (B,J,4)
    t = joints_deformed - torch.einsum('bjdq,bjq->bjq', R_j, joints_rest)  # translation (B,J,3)
    q_t = torch.cat([torch.zeros_like(t[..., :1]), t], dim=-1)        # (B,J,4)
    q_d = 0.5 * quaternion_multiply(q_t, q_r)                         # dual part
    dq = torch.cat([q_r, q_d], dim=-1)                                # (B,J,8)

    # ----- Step 3: expand weights -----
    skinning_weights_full = torch.zeros((B, V_max, J_full),
                                        dtype=vertices_rest.dtype,
                                        device=vertices_rest.device)
    if skinning_joints_mask is not None:
        mask_expand = skinning_joints_mask[:, None, :].float()
        valid_w = skinning_weights * mask_expand
        skinning_weights_full.scatter_(
            dim=2,
            index=skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
            src=valid_w
        )
    else:
        if skinning_joints_indices is not None:
            skinning_weights_full.scatter_(
                dim=2,
                index=skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
                src=skinning_weights
            )
        else:
            skinning_weights_full = skinning_weights

    # ----- Step 4: Dual-Quaternion blending -----
    w = skinning_weights_full.unsqueeze(-1)                           # (B,V,J,1)
    dq_blend = (w * dq.unsqueeze(1)).sum(dim=2)                       # (B,V,8)
    q_r_blend = F.normalize(dq_blend[..., :4], dim=-1)
    q_d_blend = dq_blend[..., 4:]
    # remove any flip ambiguity by ensuring dot product positive
    sign = torch.sign((q_r_blend[..., :1] * dq_blend[..., :1]).sum(-1, keepdim=True))
    q_r_blend = q_r_blend * sign
    q_d_blend = q_d_blend * sign

    # normalize full dual quaternion
    q_norm = q_r_blend.norm(dim=-1, keepdim=True)
    q_r_blend = q_r_blend / (q_norm + 1e-8)
    q_d_blend = q_d_blend / (q_norm + 1e-8)

    # ----- Step 5: apply to vertices -----
    # Convert vertex to quaternion form
    vq = torch.cat([torch.zeros_like(vertices_rest[..., :1]), vertices_rest], dim=-1)  # (B,V,4)
    q_r_conj = torch.cat([q_r_blend[..., :1], -q_r_blend[..., 1:]], dim=-1)

    term1 = quaternion_multiply(quaternion_multiply(q_r_blend, vq), q_r_conj)[..., 1:]  # rotated vertex
    trans = 2 * quaternion_multiply(q_d_blend, q_r_conj)[..., 1:]
    vertices_deformed = term1 + trans

    # ----- Step 6: mask invalid vertices -----
    if vertices_mask is not None:
        vertices_deformed = vertices_deformed * vertices_mask.unsqueeze(-1)

    return vertices_deformed


def compute_frame_based_lbs_vertices_deformed_batched(
    pose_deformed: torch.Tensor,
    spat_mask: torch.Tensor,
    vertices: torch.Tensor,
    skinning_weights: torch.Tensor,
    parents: torch.Tensor,
    tpos_first_frame: torch.Tensor,
    vertices_mask: torch.Tensor,
    use_raw_xyz: bool = False,
    skinning_joints_mask: torch.Tensor=None,
    inverse_bind_matrices: torch.Tensor=None,
    skinning_joints_indices: torch.Tensor=None,
    tpos_joints_transforms: torch.Tensor=None,
    vertices_tpose: torch.Tensor = None,
    tpose_xyz_full: torch.Tensor = None,
) -> torch.Tensor:
    """
    Compute frame-based LBS-deformed vertices in batch.
    Supports both raw XYZ and RIC-based joint inputs.
    """
    if not use_raw_xyz:
        tpose_xyz_full = convert_ric_to_xyz_torch(tpos_first_frame.permute(0, 3, 1, 2))
        pose_xyz_full = convert_ric_to_xyz_torch(pose_deformed.permute(0, 3, 1, 2))
    else:
        tpose_xyz_full = tpose_xyz_full.unsqueeze(1)
        pose_xyz_full = pose_deformed.unsqueeze(1)

    # remove temporal dimension
    tpose_xyz_full = tpose_xyz_full[:, 0]
    pose_xyz_full = pose_xyz_full[:, 0]

    # mask invalid joints
    spat_mask_flat = spat_mask.squeeze(1).squeeze(1).bool()
    tpose_xyz_full = tpose_xyz_full.masked_fill(~spat_mask_flat.unsqueeze(-1), 0.0)
    pose_xyz_full = pose_xyz_full.masked_fill(~spat_mask_flat.unsqueeze(-1), 0.0)

    # compute vertices_tpose if not provided
    if vertices_tpose is None:
        skinning_joints_mask_flat = skinning_joints_mask.squeeze(1).squeeze(1).bool()
        S_tpose_skin = tpos_joints_transforms @ inverse_bind_matrices
        S_tpose_skin = S_tpose_skin * skinning_joints_mask_flat.unsqueeze(-1).unsqueeze(-1).float()
        vertices_tpose = linear_blend_skinning_batch(vertices, skinning_weights, S_tpose_skin, skinning_joints_mask_flat)

    # run frame-based LBS
    if skinning_joints_mask is not None:
        vertices_deformed = frame_based_lbs_batched_masked(
            vertices_rest=vertices_tpose,
            joints_rest=tpose_xyz_full,
            joints_deformed=pose_xyz_full,
            joints_mask=spat_mask_flat,
            parents=parents,
            skinning_weights=skinning_weights,
            skinning_joints_indices=skinning_joints_indices,
            skinning_joints_mask=skinning_joints_mask.squeeze(1).squeeze(1).bool(),
            vertices_mask=vertices_mask.squeeze(1).squeeze(1),
        )
    else:
        vertices_deformed = frame_based_lbs_batched_masked(
            vertices_rest=vertices_tpose,
            joints_rest=tpose_xyz_full,
            joints_deformed=pose_xyz_full,
            joints_mask=spat_mask_flat,
            parents=parents,
            skinning_weights=skinning_weights,
            vertices_mask=vertices_mask.squeeze(1).squeeze(1),
        )

    return vertices_deformed.unsqueeze(-1)

def normalize(v, eps=1e-8):
        return v / (torch.norm(v, dim=-1, keepdim=True) + eps)
    
def safe_orthonormalize(mat, eps=1e-8):
    """
    mat: (B, J, 3, 3)
    Orthonormalize each 3x3 block safely without SVD/QR.
    """
    x = mat[..., 0]
    y = mat[..., 1]
    z = mat[..., 2]

    # Gram-Schmidt process
    x = x / (x.norm(dim=-1, keepdim=True) + eps)
    y = y - (x * y).sum(dim=-1, keepdim=True) * x
    y = y / (y.norm(dim=-1, keepdim=True) + eps)
    z = torch.cross(x, y, dim=-1)
    z = z / (z.norm(dim=-1, keepdim=True) + eps)

    return torch.stack([x, y, z], dim=-1)

# def build_local_frames_batched(joints, parents, up_vector=torch.tensor([0, 1, 0], dtype=torch.float32)):
#     """
#     joints:   (B, J, 3)
#     parents:  (B, J)
#     Returns:  (B, J, 3, 3)
#     """
#     try:
#         B, J, _ = joints.shape
#         device, dtype = joints.device, joints.dtype
#         up_vector = up_vector.to(device).expand(B, J, 3)

#         # Gather parent positions safely
#         safe_parents = parents.clone()
#         safe_parents[safe_parents < 0] = 0  # clamp root index to 0 to stay in-bounds
#         parent_pos = torch.gather(joints, 1, safe_parents[:, :, None].expand(-1, -1, 3))  # (B, J, 3)

#         # Bone direction
#         z = joints - parent_pos
#         z = normalize(z)

#         # Replace invalid root vectors with default axis
#         root_mask = (parents == -1).unsqueeze(-1)
#         z = torch.where(root_mask, torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype), z)

#         # Construct orthogonal frame
#         x = normalize(torch.cross(up_vector, z, dim=-1))
#         y = torch.cross(z, x, dim=-1)
#         frames = torch.stack([x, y, z], dim=-1)
#     except Exception as e:
#         print("Error in build_local_frames_batched:", e)
#         # print all the input tensor
#         print("joints:", joints)
#         print("parents:", parents)
#         exit(1)
#     return frames

def build_local_frames_batched(joints, parents, up_vector=torch.tensor([0, 1, 0], dtype=torch.float32)):
    """
    joints:   (B, J, 3)
    parents:  (B, J) with -1 for root
    Returns:  (B, J, 3, 3) local frames per joint

    z-axis is built primarily from the average of bone(s) from this joint to its children.
    If a joint has no children, we fall back to the original parent->joint direction.
    Root joints with no parent and no children get a default [0,0,1] axis.
    """
    try:
        B, J, _ = joints.shape
        device, dtype = joints.device, joints.dtype
        up_vector = up_vector.to(device).expand(B, J, 3)

        # --------------------------------------------------------------
        # 1) Parent positions (same as your original code)
        # --------------------------------------------------------------
        safe_parents = parents.clone()
        safe_parents[safe_parents < 0] = 0  # clamp root index to 0 to stay in-bounds
        parent_pos = torch.gather(
            joints, 1,
            safe_parents[:, :, None].expand(-1, -1, 3)
        )  # (B, J, 3)

        # --------------------------------------------------------------
        # 2) Parent-based direction (fallback): parent -> joint
        # --------------------------------------------------------------
        z_parent = joints - parent_pos                     # (B, J, 3)
        z_parent = normalize(z_parent)

        # Root: no real parent, use default axis
        root_mask = (parents == -1).unsqueeze(-1)          # (B, J, 1)
        z_parent = torch.where(
            root_mask,
            torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype),
            z_parent
        )

        # --------------------------------------------------------------
        # 3) Child-based directions: joint -> children, average per joint
        #    We want, for each joint j:
        #       z_child[j] ~ mean over children k of (joints[k] - joints[j])
        # --------------------------------------------------------------
        # For each joint k (as a "child"), its parent index is parents[:, k].
        # Compute delta for each "child" k: joints[child] - joints[parent(child)]
        delta = joints - parent_pos  # (B, J, 3), interpreted as: for each k, joints[k] - joints[parent[k]]

        # Mask out invalid children (where parents == -1)
        valid_child_mask = (parents >= 0).unsqueeze(-1).float()  # (B, J, 1)
        delta = delta * valid_child_mask                         # (B, J, 3)

        # Accumulate these deltas into the parent slot using scatter_add
        child_dirs = torch.zeros_like(joints)                    # (B, J, 3)
        child_counts = torch.zeros(B, J, 1, device=device, dtype=dtype)

        # Expand parent indices for vector scatter
        idx_expand = safe_parents[:, :, None].expand(-1, -1, 3)  # (B, J, 3)

        # Sum of child vectors per parent joint
        child_dirs.scatter_add_(1, idx_expand, delta)            # sum of children vectors
        # Count of children per parent joint
        child_counts.scatter_add_(1, safe_parents[:, :, None], valid_child_mask)

        # Average direction per joint (where it has children)
        z_child = child_dirs / (child_counts + 1e-8)
        z_child = normalize(z_child)

        # --------------------------------------------------------------
        # 4) Choose between child-based vs parent-based
        # --------------------------------------------------------------
        has_child = (child_counts.squeeze(-1) > 0).unsqueeze(-1)  # (B, J, 1)
        z = torch.where(has_child, z_child, z_parent)             # prefer children if they exist

        # For the extreme case: if a joint has neither parent nor children (isolated),
        # z_parent already used default [0,0,1], so we're fine.

        # --------------------------------------------------------------
        # 5) Construct orthogonal frame (same logic as your original)
        # --------------------------------------------------------------
        x = torch.cross(up_vector, z, dim=-1)
        # Normalize x, avoid zero-length
        x = normalize(x)
        bad_x = (x.norm(dim=-1, keepdim=True) < 1e-6)
        if bad_x.any():
            # If up is nearly parallel to z, fall back to an alternate up
            alt_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).expand_as(up_vector)
            x_alt = normalize(torch.cross(alt_up, z, dim=-1))
            x = torch.where(bad_x, x_alt, x)

        y = torch.cross(z, x, dim=-1)  # already orthogonal if z,x are
        frames = torch.stack([x, y, z], dim=-1)  # (B, J, 3, 3)

    except Exception as e:
        print("Error in build_local_frames_batched:", e)
        print("joints:", joints)
        print("parents:", parents)
        exit(1)

    return frames

def extract_primitives_batched(joints, parents):
    """
    joints:  (B,J,3)
    parents: (B,J)
    Returns:
        Xc:  (B,J,3,K) centered primitive
        M:   (B,J,1,K) mask
    """
    B, J, _ = joints.shape
    device, dtype = joints.device, joints.dtype

    # Build child mask: child_mask[b,parent,child]
    idx_parent = parents.unsqueeze(2)             # (B, J, 1)
    idx_child  = torch.arange(J, device=device).view(1,1,J)  # (1,1,J)
    child_mask = (idx_parent == idx_child).float()           # (B, J, J)

    # Parent point (joint itself)
    joints_parent   = joints.unsqueeze(2)              # (B,J,1,3)
    # Children
    joints_children = joints.unsqueeze(1).expand(B,J,J,3)

    # Concatenate parent + children (raw)
    X_raw = torch.cat(
        [joints_parent, joints_children * child_mask.unsqueeze(-1)],
        dim=2
    )                                                     # (B,J,K,3)
    X_raw = X_raw.permute(0,1,3,2)                        # (B,J,3,K)

    # Validity mask
    valid_mask = torch.cat(
        [torch.ones((B,J,1), device=device, dtype=dtype), child_mask],
        dim=2
    ).unsqueeze(2)                                        # (B,J,1,K)

    # Center primitive
    denom = valid_mask.sum(dim=-1, keepdim=True) + 1e-8   # (B,J,1,1)
    mean  = (X_raw * valid_mask).sum(dim=-1, keepdim=True) / denom
    Xc    = X_raw - mean                                  # (B,J,3,K)

    return Xc, valid_mask

def deformation_gradient_batched(Xc_r, Xc_d, M):
    """
    Xc_r: (B,J,3,K) rest centered
    Xc_d: (B,J,3,K) deformed centered
    M:    (B,J,1,K) mask

    Returns:
        F: (B,J,3,3) per-joint deformation gradient
    """
    # A = Xd Xr^T
    A = torch.einsum("bjck,bjdm->bjcd", Xc_d * M, Xc_r)  # (B,J,3,3)

    # B = Xr Xr^T
    B = torch.einsum("bjck,bjdm->bjcd", Xc_r * M, Xc_r)  # (B,J,3,3)

    # Safe inverse
    eye = torch.eye(3, device=Xc_r.device, dtype=Xc_r.dtype).view(1,1,3,3)
    B_inv = torch.linalg.inv(B + 1e-6 * eye)

    # F = A B^{-1}
    F = A @ B_inv                                         # (B,J,3,3)
    return F

def polar_decomposition_no_svd(F, iters=3):
    """
    Returns: R, closest rotation to F
    """
    R = F
    for _ in range(iters):
        R_invT = torch.linalg.inv(R).transpose(-2, -1)
        R = 0.5 * (R + R_invT)
    return R

def build_rotation_from_primitives(joints_rest, joints_deformed, parents):
    """
    Returns:
        R: (B,J,3,3)
    """

    # Rest primitive
    Xc_r, M = extract_primitives_batched(joints_rest, parents)

    # Deformed primitive
    Xc_d, _ = extract_primitives_batched(joints_deformed, parents)

    # Deformation gradient
    F = deformation_gradient_batched(Xc_r, Xc_d, M)

    # SVD-free projection to rotation
    R = polar_decomposition_no_svd(F)

    return R     # (B,J,3,3)

def build_linear_transform_from_primitives(joints_rest, joints_def, parents):
    """
    Returns:
        F: (B,J,3,3) linear transforms (no translation)
    """
    # Extract primitives for rest and deformed
    Xc_r, M_r = extract_primitives_batched(joints_rest, parents)
    Xc_d, M_d = extract_primitives_batched(joints_def, parents)

    # Compute deformation gradient F
    F = deformation_gradient_batched(Xc_r, Xc_d, M_r)  # (B,J,3,3)
    return F


import torch

def normalize(x, eps=1e-8):
    return x / (x.norm(dim=-1, keepdim=True) + eps)

"""
Compute a per-joint direction vector (unit 3D) for a *batch* of skeletons.

For each joint j:
    - If j has >=1 child, its direction is the normalized *average* of vectors
    from j to each of its children (child - parent).
    - If j has no children, fall back to the normalized parent->joint direction.
    - For the root (parents == -1), fall back direction is a fixed +Z axis.

Args:
    joints:   (B, J, 3) global joint positions
    parents:  (B, J) parent indices per joint; -1 indicates root
    eps:      small constant to avoid division by zero / stabilize normalization

Returns:
    dirs: (B, J, 3) unit directions per joint
"""
def compute_childavg_dirs_batched(joints, parents, eps=1e-8):
    B, J, _ = joints.shape
    device, dtype = joints.device, joints.dtype

    safe_parents = parents.clone()
    safe_parents[safe_parents < 0] = 0

    parent_pos = torch.gather(joints, 1, safe_parents[:, :, None].expand(-1, -1, 3))

    # parent->joint fallback
    z_parent = normalize(joints - parent_pos, eps=eps)
    root_mask = (parents == -1).unsqueeze(-1)
    z_parent = torch.where(
        root_mask,
        torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).view(1, 1, 3),
        z_parent
    )

    # child deltas (for each child k): joints[k] - joints[parent[k]]
    delta = joints - parent_pos
    valid_child = (parents >= 0).unsqueeze(-1).to(dtype)
    delta = delta * valid_child

    child_dirs   = torch.zeros_like(joints)
    child_counts = torch.zeros(B, J, 1, device=device, dtype=dtype)

    idx_expand = safe_parents[:, :, None].expand(-1, -1, 3)
    child_dirs.scatter_add_(1, idx_expand, delta)
    child_counts.scatter_add_(1, safe_parents[:, :, None], valid_child)

    z_child = normalize(child_dirs / (child_counts + eps), eps=eps)
    has_child = (child_counts.squeeze(-1) > 0).unsqueeze(-1)

    return torch.where(has_child, z_child, z_parent)

def normalize(x, eps=1e-8):
    return x / (x.norm(dim=-1, keepdim=True) + eps)

def plane_transform_childavg_u_v_consistent(
    joints_rest, joints_deformed, parents,
    ref_up=None, eps=1e-8,
    parallel_cos_thresh=0.9995,
    scale_mode="none",   # "uniform" or "none"
    debug=False,
    debug_prefix="[LBS DEBUG]",
):
    B, J, _ = joints_rest.shape
    device, dtype = joints_rest.device, joints_rest.dtype

    # --- directions ---
    u = normalize(compute_childavg_dirs_batched(joints_rest,     parents, eps=eps), eps=eps)
    v = normalize(compute_childavg_dirs_batched(joints_deformed, parents, eps=eps), eps=eps)

    cosang = (u * v).sum(dim=-1, keepdim=True)  # (B,J,1)
    near_parallel = (cosang > float(parallel_cos_thresh))  # (B,J,1)

    # --- scale (optional) ---
    safe_parents = parents.clone()
    safe_parents[safe_parents < 0] = 0
    p_rest = torch.gather(joints_rest, 1, safe_parents[:, :, None].expand(-1, -1, 3))
    p_def  = torch.gather(joints_deformed, 1, safe_parents[:, :, None].expand(-1, -1, 3))
    bone_rest = joints_rest - p_rest
    bone_def  = joints_deformed - p_def
    len_rest = bone_rest.norm(dim=-1, keepdim=True).clamp_min(eps)
    len_def  = bone_def.norm(dim=-1, keepdim=True).clamp_min(eps)

    if scale_mode == "uniform":
        s = (len_def / len_rest)
    elif scale_mode == "none":
        s = torch.ones_like(len_rest)
    else:
        raise ValueError(f"scale_mode must be 'uniform' or 'none', got {scale_mode!r}")

    I = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3).expand(B, J, 3, 3)
    M_parallel = I * s.unsqueeze(-1)  # (B,J,3,3)

    # --- pick a stable normal n ---
    n_raw = torch.cross(u, v, dim=-1)
    n_len = n_raw.norm(dim=-1, keepdim=True)

    if ref_up is None:
        ref_up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)
    ref_up = ref_up.to(device=device, dtype=dtype).view(1, 1, 3).expand(B, J, 3)

    n_alt = normalize(torch.cross(u, ref_up, dim=-1), eps=eps)
    deg = (n_alt.norm(dim=-1, keepdim=True) < 1e-6)
    if deg.any():
        ref2 = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype).view(1, 1, 3).expand(B, J, 3)
        n_alt2 = normalize(torch.cross(u, ref2, dim=-1), eps=eps)
        n_alt = torch.where(deg, n_alt2, n_alt)

    n = torch.where(n_len < 1e-6, n_alt, n_raw / (n_len + eps))
    n = normalize(n, eps=eps)

    # --- IMPORTANT FIX: build separate e2 axes for rest and deformed frames ---
    e2_u = normalize(torch.cross(n, u, dim=-1), eps=eps)
    e2_v = normalize(torch.cross(n, v, dim=-1), eps=eps)

    # If cross got tiny (rare), fall back to something orthogonal to u/v using ref_up
    e2_u_alt = normalize(torch.cross(u, ref_up, dim=-1), eps=eps)
    e2_v_alt = normalize(torch.cross(v, ref_up, dim=-1), eps=eps)
    e2_u = torch.where(e2_u.norm(dim=-1, keepdim=True) < 1e-6, e2_u_alt, e2_u)
    e2_v = torch.where(e2_v.norm(dim=-1, keepdim=True) < 1e-6, e2_v_alt, e2_v)
    e2_u = normalize(e2_u, eps=eps)
    e2_v = normalize(e2_v, eps=eps)

    E = torch.stack([u, e2_u, n], dim=-1)  # (B,J,3,3)
    F = torch.stack([v, e2_v, n], dim=-1)  # (B,J,3,3)
    M_plane = F @ E.transpose(-2, -1)

    M = torch.where(near_parallel.unsqueeze(-1), M_parallel, M_plane)

    if debug:
        with torch.no_grad():
            detM = torch.linalg.det(M)  # (B,J)
            MtM = M.transpose(-2, -1) @ M
            ortho_err = (MtM - I).reshape(B, J, -1).norm(dim=-1)
            np_frac = near_parallel.float().mean().item()
            print(f"{debug_prefix} plane_transform: near_parallel frac={np_frac:.4f} (thresh={parallel_cos_thresh})")
            print(f"{debug_prefix} det(M)     min/mean/max = {detM.min().item():.6f} / {detM.mean().item():.6f} / {detM.max().item():.6f}")
            print(f"{debug_prefix} ortho_err  min/mean/max = {ortho_err.min().item():.6e} / {ortho_err.mean().item():.6e} / {ortho_err.max().item():.6e}")

    return M

def frame_based_lbs_batched_masked(
    vertices_rest,              # (B, V_max, 3)
    joints_rest,                # (B, J_full, 3)
    joints_deformed,            # (B, J_full, 3)
    joints_mask,                # (B, J_full)
    parents,                    # (B, J_full)
    skinning_weights,           # (B, V_max, J_skin)
    skinning_joints_indices=None,    # (B, J_skin)
    skinning_joints_mask=None,  # (B, J_skin)
    vertices_mask=None,          # (B, V_max),
    return_candidates=False,
):
    """
    Batched frame-based LBS with per-joint and per-vertex masks.
    """
    B, V_max, _ = vertices_rest.shape
    J_full = joints_rest.shape[1]

    # # Step 1: Build joint transforms
    # rest_frames = build_local_frames_batched(joints_rest, parents)    # (B, J_full, 3, 3)
    # def_frames  = build_local_frames_batched(joints_deformed, parents)  # (B, J_full, 3, 3)
    # rest_inv = rest_frames.transpose(-2, -1)
    # transforms = torch.matmul(def_frames, rest_inv)  # (B, J_full, 3, 3)
        
    transforms = plane_transform_childavg_u_v_consistent(
        joints_rest, joints_deformed, parents,
    )
    
    # Apply joint mask
    if joints_mask is not None:
        mask_f = joints_mask.unsqueeze(-1).unsqueeze(-1).float()  # (B, J_full, 1, 1)
        transforms = transforms * mask_f
        joints_rest = joints_rest * joints_mask.unsqueeze(-1)
        joints_deformed = joints_deformed * joints_mask.unsqueeze(-1)

    # Step 2: Transform offsets
    vertex_offsets = vertices_rest[:, :, None, :] - joints_rest[:, None, :, :]  # (B, V, J_full, 3)
    offset_transformed = torch.einsum('bjdq,bvjq->bvjd', transforms, vertex_offsets)
    candidates = offset_transformed + joints_deformed[:, None, :, :]

    # Step 3: Scatter skinning weights into full joint space
    skinning_weights_full = torch.zeros((B, V_max, J_full),
                                        dtype=vertices_rest.dtype,
                                        device=vertices_rest.device)

    if skinning_joints_mask is not None:
        # Mask invalid skinning joints (set weights = 0)
        mask_expand = skinning_joints_mask[:, None, :].float()  # (B, 1, J_skin)
        valid_weights = skinning_weights * mask_expand          # (B, V_max, J_skin)

        # Scatter into full joint space
        skinning_weights_full.scatter_(
            dim=2,
            index=skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
            src=valid_weights
        )
    else:
        if skinning_joints_indices is not None:
            skinning_weights_full.scatter_(
                dim=2,
                index=skinning_joints_indices[:, None, :].expand(-1, V_max, -1),
                src=skinning_weights
            )
        else:
            skinning_weights_full = skinning_weights

    # Step 4: Weighted blend
    vertices_deformed = torch.sum(skinning_weights_full.unsqueeze(-1) * candidates, dim=2)

    # Step 5: Mask out invalid vertices
    if vertices_mask is not None:
        vertices_deformed = vertices_deformed * vertices_mask.unsqueeze(-1)

    if return_candidates:
        return vertices_deformed, candidates
    else:
        return vertices_deformed

def compute_lbs_vertices_from_position_batch(pose_xyz_full, spat_mask, skinning_joints_mask,
                    vertices, skinning_weights, inverse_bind_matrices, 
                    skinning_joints_indices, parents,
                    tpos_first_frame, tpos_joints_transforms):
    # assuming a.shape == b.shape == bs, J, Jdim, seqlen
    # assuming temp_mask.shape == bs, 1, 1, seqlen
    # assuming spat_mask.shape == bs, 1, 1, max_joints
    # assuming skinning_joints_mask.shape == bs, 1, 1, J_skin
    
    tpose_xyz_full = recover_from_bvh_ric_torch(tpos_first_frame.permute(0, 3, 1, 2)) # (B,T,J_full,3)
    pose_xyz_full = pose_xyz_full.permute(0, 3, 1, 2)      # (B,T,J_full,3)
    # pose_xyz_full = recover_from_bvh_ric_torch(pose.permute(0, 3, 1, 2))       # (B,T,J_full,3)
    
    # remove the temporal dim
    tpose_xyz_full = tpose_xyz_full[:,0]  # (B,J_full,3)
    pose_xyz_full = pose_xyz_full[:,0]  # (B,J_full,3)

    spat_mask_flat = spat_mask.squeeze(1).squeeze(1).bool()   # (B, J)
    # Use only valid joints in transform computation
    tpose_xyz_full = tpose_xyz_full.masked_fill(~spat_mask_flat.unsqueeze(-1), 0.0)
    pose_xyz_full = pose_xyz_full.masked_fill(~spat_mask_flat.unsqueeze(-1), 0.0)
    # compute the global joint transforms from tpose to pose
    T_tpose_to_pose = compute_global_transforms_batch(
        rest_positions=tpose_xyz_full,
        deformed_positions=pose_xyz_full,
        parents=parents,
        spat_mask=spat_mask_flat,
        allow_scale=False,
        allow_twist=True,
    )  # (B,J_full,4,4)
    T_tpose_to_pose = T_tpose_to_pose * spat_mask_flat.unsqueeze(-1).unsqueeze(-1).float()  # (B, J_full, 4, 4)
    
    T_tpose_to_pose_skin = torch.gather(
        T_tpose_to_pose,                         # (B, J_full, 4, 4)
        dim=1,
        index=skinning_joints_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, 4)
    )  # → (B, J_skin, 4, 4)
    
    skinning_joints_mask_flat = skinning_joints_mask.squeeze(1).squeeze(1).bool()   # (B, J_full)
    T_tpose_to_pose_skin = T_tpose_to_pose_skin * skinning_joints_mask_flat.unsqueeze(-1).unsqueeze(-1).float()  # (B,J_skin,4,4)
    S_skin = T_tpose_to_pose_skin @ tpos_joints_transforms @ inverse_bind_matrices  # (B, J_skin, 4, 4)
    S_skin = S_skin * skinning_joints_mask_flat.unsqueeze(-1).unsqueeze(-1).float()  # (B, J_skin, 4, 4)
    skinning_weights = skinning_weights * skinning_joints_mask_flat.unsqueeze(1).float()  # (B, V, J_skin)
    vertices_deform = linear_blend_skinning_batch(vertices, skinning_weights, S_skin, skinning_joints_mask_flat) # (B, V, 3)
    vertices_deform = vertices_deform.unsqueeze(-1)         # (B, V, 3, 1)
    
    return vertices_deform


def compute_lbs_vertices_batch(pose, spat_mask, skinning_joints_mask,
                    vertices, skinning_weights, inverse_bind_matrices, 
                    skinning_joints_indices, parents,
                    tpos_first_frame, tpos_joints_transforms):
    # assuming a.shape == b.shape == bs, J, Jdim, seqlen
    # assuming temp_mask.shape == bs, 1, 1, seqlen
    # assuming spat_mask.shape == bs, 1, 1, max_joints
    # assuming skinning_joints_mask.shape == bs, 1, 1, J_skin
    
    tpose_xyz_full = recover_from_bvh_ric_torch(tpos_first_frame.permute(0, 3, 1, 2)) # (B,T,J_full,3)
    pose_xyz_full = recover_from_bvh_ric_torch(pose.permute(0, 3, 1, 2))       # (B,T,J_full,3)
    
    # remove the temporal dim
    tpose_xyz_full = tpose_xyz_full[:,0]  # (B,J_full,3)
    pose_xyz_full = pose_xyz_full[:,0]  # (B,J_full,3)

    spat_mask_flat = spat_mask.squeeze(1).squeeze(1).bool()   # (B, J)
    # Use only valid joints in transform computation
    tpose_xyz_full = tpose_xyz_full.masked_fill(~spat_mask_flat.unsqueeze(-1), 0.0)
    pose_xyz_full = pose_xyz_full.masked_fill(~spat_mask_flat.unsqueeze(-1), 0.0)
    # compute the global joint transforms from tpose to pose
    T_tpose_to_pose = compute_global_transforms_batch(
        rest_positions=tpose_xyz_full,
        deformed_positions=pose_xyz_full,
        parents=parents,
        spat_mask=spat_mask_flat,
        allow_scale=False,
        allow_twist=True,
    )  # (B,J_full,4,4)
    T_tpose_to_pose = T_tpose_to_pose * spat_mask_flat.unsqueeze(-1).unsqueeze(-1).float()  # (B, J_full, 4, 4)
    
    T_tpose_to_pose_skin = torch.gather(
        T_tpose_to_pose,                         # (B, J_full, 4, 4)
        dim=1,
        index=skinning_joints_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, 4)
    )  # → (B, J_skin, 4, 4)
    
    skinning_joints_mask_flat = skinning_joints_mask.squeeze(1).squeeze(1).bool()   # (B, J_full)
    T_tpose_to_pose_skin = T_tpose_to_pose_skin * skinning_joints_mask_flat.unsqueeze(-1).unsqueeze(-1).float()  # (B,J_skin,4,4)
    S_skin = T_tpose_to_pose_skin @ tpos_joints_transforms @ inverse_bind_matrices  # (B, J_skin, 4, 4)
    S_skin = S_skin * skinning_joints_mask_flat.unsqueeze(-1).unsqueeze(-1).float()  # (B, J_skin, 4, 4)
    skinning_weights = skinning_weights * skinning_joints_mask_flat.unsqueeze(1).float()  # (B, V, J_skin)
    vertices_deform = linear_blend_skinning_batch(vertices, skinning_weights, S_skin, skinning_joints_mask_flat) # (B, V, 3)
    vertices_deform = vertices_deform.unsqueeze(-1)         # (B, V, 3, 1)
    
    return vertices_deform

    
def linear_blend_skinning_batch(
    vertices: torch.Tensor,         # (B, N, 3)
    weights: torch.Tensor,          # (B, N, J)
    S: torch.Tensor,                # (B, J, 4, 4) or (B, F, J, 4, 4)
    spat_mask: torch.Tensor = None  # (B, J) optional joint validity mask
) -> torch.Tensor:
    """
    Batched linear blend skinning (LBS) with optional joint mask.
    """
    B, N, _ = vertices.shape
    _, _, J = weights.shape
    device, dtype = vertices.device, vertices.dtype

    if spat_mask is not None:
        weights = weights * spat_mask[:, None, :].float()  # mask invalid joints
        if S.ndim == 4:
            S = S * spat_mask[:, :, None, None].float()
        elif S.ndim == 5:
            S = S * spat_mask[:, None, :, None, None].float()

    Vh = torch.cat([vertices, torch.ones((B, N, 1), device=device, dtype=dtype)], dim=-1)  # (B, N, 4)

    if S.ndim == 4:  # (B, J, 4, 4)
        Vh_exp = Vh.unsqueeze(2)                               # (B, N, 1, 4)
        S_exp = S.unsqueeze(1)                                 # (B, 1, J, 4, 4)
        Vj = torch.matmul(S_exp, Vh_exp.unsqueeze(-1)).squeeze(-1)[..., :3]  # (B, N, J, 3)
        w = weights.unsqueeze(-1)                              # (B, N, J, 1)
        return (Vj * w).sum(dim=2)                             # (B, N, 3)

    elif S.ndim == 5:  # (B, F, J, 4, 4)
        B, F, J, _, _ = S.shape
        Vh = Vh.unsqueeze(1)                                   # (B, 1, N, 4)
        S = S.unsqueeze(2)                                     # (B, F, 1, J, 4, 4)
        Vj = torch.matmul(S, Vh.unsqueeze(-1)).squeeze(-1)[..., :3]  # (B, F, N, J, 3)
        w = weights.unsqueeze(1).unsqueeze(-1)                 # (B, 1, N, J, 1)
        V_out = (Vj * w).sum(dim=3)                            # (B, F, N, 3)
        return V_out[:, 0] if F == 1 else V_out

    else:
        raise ValueError(f"S must be (B,J,4,4) or (B,F,J,4,4), got {tuple(S.shape)}")

def compute_primary_axes_batch(
    positions: torch.Tensor,         # (B, J, 3)
    parents: torch.Tensor,          # (B, J)
    spat_mask: torch.Tensor = None  # (B, J) optional joint validity mask
) -> torch.Tensor:
    """
    Computes a primary axis per joint, optionally masking invalid joints.
    """
    B, J, _ = positions.shape
    device, dtype = positions.device, positions.dtype

    parents_exp = parents[:, None, :]                                # (B,1,J)
    js = torch.arange(J, device=device)[None, :, None]               # (1,J,1)
    child_mask = (parents_exp == js).to(dtype)                       # (B,J,J)

    diffs = positions[:, None, :, :] - positions[:, :, None, :]      # (B,J,J,3)
    axis_child = (diffs * child_mask[..., None]).sum(dim=2)
    child_count = child_mask.sum(dim=-1, keepdim=True)
    has_child = child_count > 0
    axis_child = axis_child / torch.clamp(child_count, min=1e-6)

    parent_idx = torch.clamp(parents, min=0)
    axis_parent = positions - torch.gather(
        positions, 1, parent_idx[..., None].expand(-1, -1, 3)
    )

    axis_parent[parents == -1] = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)
    axis = torch.where(has_child.expand_as(axis_child), axis_child, axis_parent)

    if spat_mask is not None:
        axis = axis * spat_mask.unsqueeze(-1).float()

    return torch.nn.functional.normalize(axis, dim=-1)

def compute_global_transforms_affine_batch(
    rest_positions: torch.Tensor,         # (B, J, 3)
    deformed_positions: torch.Tensor,     # (B, J, 3)
    parents: torch.Tensor,                # (B, J)
    spat_mask: torch.Tensor = None,       # (B, J) optional joint validity mask
    use_true_affine: bool = False         # if True, preserve scale + shear
):
    """
    Compute global transforms from rest to deformed positions.
    If use_true_affine is True, captures full affine (rotation + scale + shear).
    Otherwise, normalizes bone vectors → only rotation-like transforms.
    """
    B, J, _ = rest_positions.shape
    device, dtype = rest_positions.device, rest_positions.dtype

    # Build child-parent edge vectors
    child_mask = (parents[:, None, :] == torch.arange(J, device=device)[None, :, None]).float()  # (B, J, J)
    if spat_mask is not None:
        child_mask = child_mask * spat_mask[:, None, :] * spat_mask[:, :, None]

    rest_dirs = rest_positions[:, None, :, :] - rest_positions[:, :, None, :]
    def_dirs  = deformed_positions[:, None, :, :] - deformed_positions[:, :, None, :]

    rest_vecs = (rest_dirs * child_mask[..., None]).sum(dim=2)  # (B, J, 3)
    def_vecs  = (def_dirs  * child_mask[..., None]).sum(dim=2)  # (B, J, 3)

    # Normalize (only if not using true affine)
    if not use_true_affine:
        rest_vecs = torch.nn.functional.normalize(rest_vecs, dim=-1)
        def_vecs  = torch.nn.functional.normalize(def_vecs,  dim=-1)

    def safe_normalize(v, eps=1e-8):
        norm = torch.linalg.norm(v, dim=-1, keepdim=True)
        return v / (norm + eps)

    def make_safe_frame(d, up1, up2, eps=1e-8):
        z = safe_normalize(d, eps)
        x = torch.cross(up1, z, dim=-1)
        x = safe_normalize(x, eps)

        # Handle degeneracy
        degenerate = (torch.linalg.norm(x, dim=-1) < 1e-6)
        if degenerate.any():
            alt_x = torch.cross(up2, z, dim=-1)
            alt_x = safe_normalize(alt_x, eps)
            x[degenerate] = alt_x[degenerate]

        y = torch.cross(z, x, dim=-1)
        y = safe_normalize(y, eps)

        return torch.stack([x, y, z], dim=-1)  # (B, J, 3, 3)

    up1 = torch.tensor([0, 1, 0], device=device, dtype=dtype).expand(B, J, 3)
    up2 = torch.tensor([1, 0, 0], device=device, dtype=dtype).expand(B, J, 3)

    rest_frames = make_safe_frame(rest_vecs, up1, up2)
    def_frames  = make_safe_frame(def_vecs,  up1, up2)

    rest_inv = torch.linalg.pinv(rest_frames)
    A = torch.matmul(def_frames, rest_inv)  # (B, J, 3, 3)

    t = deformed_positions - torch.matmul(A, rest_positions.unsqueeze(-1)).squeeze(-1)

    T = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).unsqueeze(0).expand(B, J, 4, 4).clone()
    T[:, :, :3, :3] = A
    T[:, :, :3, 3] = t

    if spat_mask is not None:
        T = T * spat_mask.unsqueeze(-1).unsqueeze(-1).float()

    return T

def compute_global_transforms_batch(
    rest_positions: torch.Tensor,         # (B, J, 3)
    deformed_positions: torch.Tensor,     # (B, J, 3)
    parents: torch.Tensor,                # (B, J)
    spat_mask: torch.Tensor = None,       # (B, J) optional joint validity mask
    allow_scale: bool = False,
    allow_twist: bool = False             # if True, include twist from children
):
    """
    Compute global SE(3) transforms from rest to deformed positions.
    Includes swing by default. Optionally includes twist (from child direction)
    and scaling (from bone length changes).
    """
    B, J, _ = rest_positions.shape
    device, dtype = rest_positions.device, rest_positions.dtype

    # 1. Compute swing rotation
    z_r = compute_primary_axes_batch(rest_positions, parents, spat_mask)  # (B, J, 3)
    z_d = compute_primary_axes_batch(deformed_positions, parents, spat_mask)  # (B, J, 3)
    R_swing = t_rot_between_batch(z_r.reshape(-1, 3), z_d.reshape(-1, 3)).reshape(B, J, 3, 3)

    R_total = R_swing  # default to swing-only

    # 2. Prepare child mask if twist or scale is enabled
    child_mask = None
    if allow_twist or allow_scale:
        parents_exp = parents[:, None, :]  # (B, 1, J)
        js = torch.arange(J, device=device)[None, :, None]  # (1, J, 1)
        child_mask = (parents_exp == js).to(dtype)  # (B, J, J)

        if spat_mask is not None:
            child_mask = child_mask * spat_mask[:, None, :] * spat_mask[:, :, None]

    # 3. Add twist if allowed
    if allow_twist:
        # Direction from joint to its children in rest and deformed
        rest_dirs = rest_positions[:, None, :, :] - rest_positions[:, :, None, :]  # (B, J, J, 3)
        def_dirs  = deformed_positions[:, None, :, :] - deformed_positions[:, :, None, :]  # (B, J, J, 3)

        rest_dirs = (rest_dirs * child_mask[..., None]).sum(dim=2)  # (B, J, 3)
        def_dirs  = (def_dirs  * child_mask[..., None]).sum(dim=2)

        rest_dirs = torch.nn.functional.normalize(rest_dirs, dim=-1)
        def_dirs  = torch.nn.functional.normalize(def_dirs, dim=-1)

        R_twist = t_rot_between_batch(rest_dirs.reshape(-1, 3), def_dirs.reshape(-1, 3)).reshape(B, J, 3, 3)

        # Inherit parent twist for joints with ≤ 1 child
        child_counts = child_mask.sum(dim=-1)  # (B, J)
        inherit_mask = (child_counts <= 1).unsqueeze(-1).unsqueeze(-1)  # (B, J, 1, 1)

        for j in range(J):
            parent_j = parents[:, j]  # (B,)
            mask_j = inherit_mask[:, j]  # (B, 1, 1)
            batch_indices = torch.arange(B, device=device)
            parent_indices = parent_j
            R_twist[batch_indices, j] = torch.where(
                mask_j.expand(B, 3, 3),
                R_twist[batch_indices, parent_indices],
                R_twist[batch_indices, j]
            )

        # Root has no twist
        R_twist[:, 0] = torch.eye(3, device=device, dtype=dtype).expand(B, 3, 3)

        R_total = torch.matmul(R_twist, R_swing)

    # 4. Optional scale (based on bone lengths)
    if allow_scale:
        rest_diff = rest_positions[:, None, :, :] - rest_positions[:, :, None, :]
        def_diff  = deformed_positions[:, None, :, :] - deformed_positions[:, :, None, :]

        rest_len = torch.norm(rest_diff, dim=-1)
        def_len  = torch.norm(def_diff, dim=-1)

        child_counts = child_mask.sum(dim=-1)  # (B, J)
        r_mean = (rest_len * child_mask).sum(dim=-1) / torch.clamp(child_counts, min=1e-6)
        d_mean = (def_len  * child_mask).sum(dim=-1) / torch.clamp(child_counts, min=1e-6)

        s = torch.ones((B, J), dtype=dtype, device=device)
        valid_mask = child_counts > 0
        s[valid_mask] = d_mean[valid_mask] / torch.clamp(r_mean[valid_mask], min=1e-12)
    else:
        s = torch.ones((B, J), dtype=dtype, device=device)

    # 5. Build SE(3) transforms
    sR = R_total * s[:, :, None, None]
    t = deformed_positions - torch.matmul(sR, rest_positions.unsqueeze(-1)).squeeze(-1)

    T = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).unsqueeze(0).expand(B, J, 4, 4).clone()
    T[:, :, :3, :3] = sR
    T[:, :, :3, 3] = t

    if spat_mask is not None:
        T = T * spat_mask.unsqueeze(-1).unsqueeze(-1).float()

    return T

# =========================
# Minimal batched torch math utils
# =========================

def t_rot_between_batch(v_from: torch.Tensor, v_to: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Batched swing-only rotation matrices aligning v_from -> v_to.
    Args:
        v_from, v_to: (N, 3)
    Returns:
        rot: (N, 3, 3)
    """
    a = t_normalize(v_from, eps)  # (N, 3)
    b = t_normalize(v_to, eps)    # (N, 3)

    cross = torch.cross(a, b, dim=-1)  # (N, 3)
    dot = (a * b).sum(dim=-1, keepdim=True)  # (N, 1)
    s = torch.linalg.norm(cross, dim=-1, keepdim=True)  # (N, 1)

    # Initialize with identity
    eye = torch.eye(3, device=a.device, dtype=a.dtype).unsqueeze(0).expand(v_from.shape[0], -1, -1)
    R = eye.clone()

    # Case 1: regular Rodrigues
    valid = (s > eps).squeeze(-1)  # Now valid is (N,)
    angle = torch.atan2(s[valid], dot[valid])
    R[valid] = batch_rodrigues(cross[valid], angle.squeeze(-1))

    # Case 2: 180-degree flip
    opposite = (s < eps) & (dot < 0)
    if opposite.any():
        cands = torch.tensor([[1., 0., 0.],
                              [0., 1., 0.],
                              [0., 0., 1.]], dtype=a.dtype, device=a.device)  # (3, 3)
        cand_dot = torch.matmul(a[opposite], cands.T)  # (M, 3)
        min_indices = torch.argmin(torch.abs(cand_dot), dim=1)  # (M,)
        axis = torch.cross(a[opposite], cands[min_indices])  # (M, 3)
        axis = t_normalize(axis, eps)
        R[opposite] = batch_rodrigues(axis, torch.full_like(axis[:, 0], torch.pi))

    return R  # (N, 3, 3)

def batch_rodrigues(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """
    Batched Rodrigues rotation.
    Args:
        axis: (N, 3), angle: (N,)
    Returns:
        rot: (N, 3, 3)
    """
    x, y, z = axis.unbind(-1)
    c = torch.cos(angle)
    s = torch.sin(angle)
    C = 1 - c

    R = torch.zeros(axis.shape[0], 3, 3, device=axis.device, dtype=axis.dtype)
    R[:, 0, 0] = c + x * x * C
    R[:, 0, 1] = x * y * C - z * s
    R[:, 0, 2] = x * z * C + y * s
    R[:, 1, 0] = y * x * C + z * s
    R[:, 1, 1] = c + y * y * C
    R[:, 1, 2] = y * z * C - x * s
    R[:, 2, 0] = z * x * C - y * s
    R[:, 2, 1] = z * y * C + x * s
    R[:, 2, 2] = c + z * z * C
    return R

# =========================
# Minimal torch math utils
# =========================

def t_normalize(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    n = torch.linalg.norm(v, dim=-1, keepdim=True)
    return v / torch.clamp(n, min=eps)

def t_rodrigues(axis: torch.Tensor, angle) -> torch.Tensor:
    """
    Single-rotation Rodrigues. axis: (3,), angle: float or scalar tensor -> R:(3,3)
    """
    if not isinstance(angle, torch.Tensor):
        angle = torch.tensor(float(angle), dtype=axis.dtype, device=axis.device)
    a = axis
    an = torch.linalg.norm(a)
    if an < 1e-12:
        return torch.eye(3, dtype=axis.dtype, device=axis.device)
    a = a / an
    x, y, z = a
    c = torch.cos(angle)
    s = torch.sin(angle)
    C = 1.0 - c
    R = torch.empty((3, 3), dtype=axis.dtype, device=axis.device)
    R[0, 0] = c + x * x * C
    R[0, 1] = x * y * C - z * s
    R[0, 2] = x * z * C + y * s
    R[1, 0] = y * x * C + z * s
    R[1, 1] = c + y * y * C
    R[1, 2] = y * z * C - x * s
    R[2, 0] = z * x * C - y * s
    R[2, 1] = z * y * C + x * s
    R[2, 2] = c + z * z * C
    return R

def t_rot_between(v_from: torch.Tensor, v_to: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Swing-only rotation aligning v_from -> v_to. Inputs: (3,), returns (3,3).
    """
    a = t_normalize(v_from)
    b = t_normalize(v_to)
    cross = torch.cross(a, b)
    dot = (a * b).sum()
    s = torch.linalg.norm(cross)
    if s < eps and dot > 0:
        return torch.eye(3, dtype=a.dtype, device=a.device)
    if s < eps and dot < 0:
        # opposite: rotate 180° around any axis orthogonal to a
        cands = torch.tensor([[1., 0., 0.],
                              [0., 1., 0.],
                              [0., 0., 1.]], dtype=a.dtype, device=a.device)
        cand = cands[torch.argmin(torch.abs(cands @ a))]
        axis = torch.cross(a, cand)
        axis = t_normalize(axis)
        return t_rodrigues(axis, torch.pi)
    angle = torch.atan2(s, dot)
    return t_rodrigues(cross, angle)

def children_from_parents(parents) -> list:
    """parents: (J,) -> python list of children indices per joint"""
    if isinstance(parents, torch.Tensor):
        parents = parents.detach().cpu().numpy()
    J = len(parents)
    ch = [[] for _ in range(J)]
    for j in range(1, J):
        p = int(parents[j])
        if p >= 0:
            ch[p].append(j)
    return ch

def primary_axis(pts: torch.Tensor, j: int, children, parents, eps: float = 1e-10) -> torch.Tensor:
    """z-axis: joint->children average; leaf uses parent->joint; root fallback = +Z"""
    cj = children[j]
    if len(cj) > 0:
        vecs = [pts[k] - pts[j] for k in cj]
        v = torch.stack(vecs, dim=0).sum(dim=0)
        if torch.linalg.norm(v) < eps:
            lens = torch.stack([torch.linalg.norm(vv) for vv in vecs])
            v = vecs[int(torch.argmax(lens))]
    else:
        p = int(parents[j])
        if p >= 0:
            v = pts[j] - pts[p]
        else:
            v = torch.tensor([0., 0., 1.], dtype=pts.dtype, device=pts.device)
    return t_normalize(v)

# =========================
# Skinning & transforms
# =========================

def linear_blend_skinning_torch(vertices: torch.Tensor, weights: torch.Tensor, S: torch.Tensor):
    """
    vertices: (N,3), weights: (N,J), S: (J,4,4) or (F,J,4,4)
    -> (N,3) or (F,N,3) if F>1 (squeezed to (N,3) when F==1)
    """
    Vh = torch.cat([vertices, torch.ones(vertices.shape[0], 1, dtype=vertices.dtype, device=vertices.device)], dim=1)  # (N,4)
    VhT = Vh.t()  # (4,N)

    if S.ndim == 3:
        JV = (S @ VhT).permute(0, 2, 1)            # (J,N,4)
        JV3 = JV[:, :, :3]                          # (J,N,3)
        W = weights.t().unsqueeze(-1)               # (J,N,1)
        return (JV3 * W).sum(dim=0)                 # (N,3)
    elif S.ndim == 4:
        JV = (S @ VhT).permute(0, 1, 3, 2)          # (F,J,N,4)
        JV3 = JV[..., :3]                           # (F,J,N,3)
        W = weights.t().unsqueeze(0).unsqueeze(-1)  # (1,J,N,1)
        V_out = (JV3 * W).sum(dim=1)                # (F,N,3)
        return V_out[0] if V_out.shape[0] == 1 else V_out
    else:
        raise ValueError(f"S must be (J,4,4) or (F,J,4,4); got {tuple(S.shape)}")


def compute_global_transforms_swing_torch(
    rest_positions: torch.Tensor,       # (J,3)
    deformed_positions: torch.Tensor,   # (J,3)
    parents,                            # (J,)
    allow_scale: bool = False,
):
    """
    Build global 4x4 transforms T_j mapping rest->deformed (swing-only + optional per-joint scale).
    Returns T: (J,4,4)
    """
    device = rest_positions.device
    dtype = rest_positions.dtype
    children = children_from_parents(parents)
    J = rest_positions.shape[0]
    T = torch.zeros((J, 4, 4), dtype=dtype, device=device)

    for j in range(J):
        z_r = primary_axis(rest_positions, j, children, parents)      # (3,)
        z_d = primary_axis(deformed_positions, j, children, parents)  # (3,)
        R = t_rot_between(z_r, z_d)                                   # (3,3)

        if allow_scale and len(children[j]) > 0:
            r_l = []
            d_l = []
            for k in children[j]:
                r_l.append(torch.linalg.norm(rest_positions[k] - rest_positions[j]))
                d_l.append(torch.linalg.norm(deformed_positions[k] - deformed_positions[j]))
            r_mean = torch.stack(r_l).mean() if r_l else torch.tensor(1.0, dtype=dtype, device=device)
            d_mean = torch.stack(d_l).mean() if d_l else torch.tensor(1.0, dtype=dtype, device=device)
            s = (d_mean / torch.clamp(r_mean, min=1e-12)).item()
        else:
            s = 1.0

        sR = s * R
        t = deformed_positions[j] - (sR @ rest_positions[j])

        T[j] = torch.eye(4, dtype=dtype, device=device)
        T[j, :3, :3] = sR
        T[j, :3, 3] = t
    return T

# =========================
# Name mapping helpers
# =========================

def normalize_joint_name(name: str) -> str:
    s = str(name)
    s = s.replace('End Site', '').replace('#name:', '').replace(':', ' ')
    return s.strip()

def canonicalize_skin_names(skinning_joints_names) -> list:
    """
    Accept a NumPy array of names (dtype=str or object).
    Return a Python list[str] in skin index order (0..J_skin-1).
    """
    arr = np.asarray(skinning_joints_names)
    if arr.ndim != 1:
        arr = arr.ravel()
    # Robust to bytes/object/unicode
    try:
        return arr.astype(str).tolist()
    except Exception:
        return [str(x) for x in arr.tolist()]

def build_skin_to_motion_idx(skin_names, motion_names):
    exact = {str(n): i for i, n in enumerate(motion_names)}
    norm = {}
    for i, n in enumerate(motion_names):
        norm.setdefault(normalize_joint_name(n), i)
    idxs, missing = [], []
    for s in skin_names:
        if str(s) in exact:
            idxs.append(exact[str(s)])
        else:
            key = normalize_joint_name(s)
            if key in norm:
                idxs.append(norm[key])
            else:
                missing.append(s)
    if missing:
        raise RuntimeError(f"[Mapping] Missing motion indices for: {missing}")
    return np.asarray(idxs, dtype=np.int64)

# =========================
# Example main
# =========================

if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser()
    parser.add_argument('--cond_file',   type=str, default='dataset/truebones/zoo/truebones_processed_skinning/cond.npy')
    parser.add_argument('--motion_file', type=str, default='dataset/truebones/zoo/truebones_processed_skinning/motions/Bear___RiseRoar_91.npy')
    parser.add_argument('--object_type', type=str, default='Bear')
    args = parser.parse_args()

    # Load rigging + motion (numpy -> torch)
    cond = np.load(args.cond_file, allow_pickle=True).item()[args.object_type]
    motion_data = np.load(args.motion_file, allow_pickle=True)

    device = torch.device('cpu')  # switch to 'cuda' if desired

    vertices = torch.from_numpy(cond['vertices']).to(device=device, dtype=torch.float32)         # (N,3)
    faces = cond['faces']
    weights = torch.from_numpy(cond['skinning_weights']).to(device=device, dtype=torch.float32)  # (N,J_skin)
    bone_transforms = torch.from_numpy(cond['tpos_joints_transforms']).to(device=device, dtype=torch.float32)[0]  # (J_skin,4,4)
    inv_bind = torch.from_numpy(cond['inverse_bind_matrices']).to(device=device, dtype=torch.float32)      # (J_skin,4,4)
    tpos_first_frame = torch.from_numpy(cond['tpos_first_frame']).to(device=device, dtype=torch.float32)  # (J_full,13)
    motion = torch.from_numpy(motion_data).to(device=device, dtype=torch.float32)  # (T, J_full, 13)
    parents_full = cond['parents']
    joint_names = cond['joints_names']
    skinning_joints_names = cond['skinning_joints_names']  # NOW: np.ndarray of names

    # Names & mapping (skin -> full motion indices)
    skin_names = canonicalize_skin_names(skinning_joints_names)                 # (J_skin,) list[str]
    motion_names_full = [str(n) for n in list(joint_names)]                     # (J_full,)
    skin_to_motion_idx = build_skin_to_motion_idx(skin_names, motion_names_full)
    J_skin = len(skin_names)

    # Bind globals (inverse of inverse bind)
    T_bind_global = torch.linalg.inv(inv_bind)                                  # (J_skin,4,4)

    # bone_transforms are global T for the T-pose (skin order)
    T_tpose_skin = bone_transforms                                              # (J_skin,4,4)

    # Decode T-pose & motion joint positions for FULL skeleton (numpy->torch)
    tpose_xyz_full = recover_from_bvh_ric_torch(tpos_first_frame[None, ...])[0]       # (J_full,3)

    joint_xyz_seq_full = recover_from_bvh_ric_torch(motion)   # (T,J_full,3)
    num_frames = joint_xyz_seq_full.shape[0]

    # Sanity: bind skinning ~ identity
    S_bind = T_bind_global @ inv_bind                                           # (J_skin,4,4)
    V_bind = linear_blend_skinning_torch(vertices, weights, S_bind)
    bind_err = torch.linalg.norm(V_bind - vertices, dim=1)
    print(f"[Bind sanity] mean |Δv|={bind_err.mean().item():.6e} | max |Δv|={bind_err.max().item():.6e}")

    # Compose bind->tpose once (skin joint order)
    T_bind_to_tpose_skin = T_tpose_skin @ inv_bind                              # (J_skin,4,4)

    # T-pose skinning (bind->tpose) — delta-only
    V_tpose = linear_blend_skinning_torch(vertices, weights, T_bind_to_tpose_skin)
    tpose_err = torch.linalg.norm(V_tpose - vertices, dim=1)
    print(f"[T-pose (bind->tpose)] mean |Δv|={tpose_err.mean().item():.6e} | max |Δv|={tpose_err.max().item():.6e}")

    # Output folder
    out_path = "output_skinning_debug_torch"
    if os.path.exists(out_path):
        import shutil
        shutil.rmtree(out_path)
    os.makedirs(out_path, exist_ok=True)

    # Motion frames (sample every 10)
    for f in range(0, num_frames, 10):
        pose_full = joint_xyz_seq_full[f]  # (J_full,3)

        # (1) Estimate FULL delta tpose->pose (keep End Sites)
        T_tpose_to_pose_full = compute_global_transforms_swing_torch(
            rest_positions=tpose_xyz_full,
            deformed_positions=pose_full,
            parents=parents_full,
            allow_scale=False,
        )  # (J_full,4,4)

        # (2) Subselect to influencing joints
        idx = torch.as_tensor(skin_to_motion_idx, dtype=torch.long, device=device)
        T_tpose_to_pose_skin = T_tpose_to_pose_full.index_select(dim=0, index=idx)  # (J_skin,4,4)

        # (3) Skinning matrix S = (tpose->pose) @ (bind->tpose)
        S_skin = T_tpose_to_pose_skin @ T_bind_to_tpose_skin                         # (J_skin,4,4)

        V_f = linear_blend_skinning_torch(vertices, weights, S_skin)                            # (N,3)

        # save scatter
        try:
            import matplotlib.pyplot as plt
            V_np = V_f.detach().cpu().numpy()
            plt.figure(figsize=(8, 8))
            ax = plt.axes(projection='3d')
            ax.scatter(V_np[:, 0], V_np[:, 1], V_np[:, 2], s=1)
            ax.set_title(f"Frame {f} deformed vertices")
            ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
            ax.view_init(elev=30, azim=45)
            plt.savefig(os.path.join(out_path, f"frame_{f:04d}_deformed_vertices.png"))
            plt.close()
        except Exception as e:
            print("[Plot warn]", e)

        # export mesh
        mesh = trimesh.Trimesh(vertices=V_f.detach().cpu().numpy(), faces=faces, process=False)
        mesh.export(os.path.join(out_path, f"frame_{f:04d}_deformed.ply"))