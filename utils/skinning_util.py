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
