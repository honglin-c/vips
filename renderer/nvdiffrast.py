from typing import Any, Optional, Tuple, Union, List
from jaxtyping import Float, Int
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr

from .utils import homogenize_vector, batch_inverse_affine

def apply_view_projection_matrices(
    vertices: Union[Float[torch.Tensor, "B V 3"], Float[torch.Tensor, "B V 4"]],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat: Float[torch.Tensor, "B 4 4"],
    vn: Optional[Union[Float[torch.Tensor, "B N 3"], Float[torch.Tensor, "B N 4"]]] = None,
    light: Any = None,
) -> Tuple[
    Float[torch.Tensor, "B V 4"],
    Float[torch.Tensor, "B V 4"],
    Optional[Float[torch.Tensor, "B N 3"]],
    Any,
]:
    if vertices.shape[-1] == 3:
        vertices = homogenize_vector(vertices, 1.0)

    inv_cam2world = batch_inverse_affine(cam2world)
    v_eye = torch.matmul(vertices, inv_cam2world.transpose(1, 2))
    v_clip = torch.matmul(v_eye, proj_mat.transpose(1, 2))

    vn_eye = None
    if vn is not None:
        if vn.shape[-1] == 3:
            vn = homogenize_vector(vn, 0.0)
        vn_eye = torch.matmul(vn, cam2world.transpose(1, 2))[..., :3]

    light_eye = None
    if light is not None:
        light_pos = homogenize_vector(light.position[None, ...].expand(vertices.shape[0], -1), 1.0)
        light_eye_pos = torch.matmul(light_pos, inv_cam2world.transpose(1, 2))
        light_eye = light.copy()
        light_eye.position = light_eye_pos[..., :3]

    return v_clip, v_eye, vn_eye, light_eye


def render(
    vertices: Float[torch.Tensor, "B V 3"],
    faces: Int[torch.Tensor, "F 3"],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat: Float[torch.Tensor, "B 4 4"],
    img_height: int,
    img_width: int,
    vc: Optional[Float[torch.Tensor, "B V 3"]] = None,
    uvs: Optional[Float[torch.Tensor, "B V 2"]] = None,
    tex_inds: Optional[Int[torch.Tensor, "F 3"]] = None,
    tex: Optional[Float[torch.Tensor, "B H_T W_T 3"]] = None,
    vn: Optional[Float[torch.Tensor, "B V 3"]] = None,
    vn_inds: Optional[Int[torch.Tensor, "F 3"]] = None,
    bg_color: Float[torch.Tensor, "3"] = torch.ones(3),
    use_opengl: bool = False,
    device: torch.device = torch.device("cuda"),
    ss_scale: float = 1.0,
) -> Tuple[Float[torch.Tensor, "B H W 3"], Float[torch.Tensor, "B H W 4"]]:
    B = vertices.shape[0]
    ctx = dr.RasterizeCudaContext(device) if not use_opengl else dr.RasterizeGLContext(device)

    img_height_ss = int(img_height * ss_scale)
    img_width_ss = int(img_width * ss_scale)

    v_clip, _, _, _ = apply_view_projection_matrices(vertices, cam2world, proj_mat, vn)
    rast_out, img_deriv = dr.rasterize(ctx, v_clip, faces, resolution=(img_height_ss, img_width_ss))

    has_tex = uvs is not None and tex_inds is not None and tex is not None
    if has_tex:
        uvs_interp, _ = dr.interpolate(uvs, rast_out, tex_inds)
        img = dr.texture(tex, uvs_interp)
    else:
        assert vc is not None
        img, _ = dr.interpolate(vc, rast_out, faces)

    img = dr.antialias(img, rast_out, v_clip, faces)
    fg_mask = (rast_out[..., 3:4] > 0.0).float()
    img = img * fg_mask + bg_color[None, None, None, :].to(img.device) * (1.0 - fg_mask)

    img = torch.flip(img, dims=[2])
    img_deriv = torch.flip(img_deriv, dims=[2])

    if ss_scale > 1.0:
        img = F.interpolate(img.permute(0, 3, 1, 2), (img_height, img_width), mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1)
        img_deriv = F.interpolate(img_deriv.permute(0, 3, 1, 2), (img_height, img_width), mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1)

    return img, img_deriv


def render_depth(
    vertices: Float[torch.Tensor, "B V 3"],
    faces: Int[torch.Tensor, "F 3"],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat: Float[torch.Tensor, "B 4 4"],
    img_height: int,
    img_width: int,
    use_opengl: bool = False,
    device: torch.device = torch.device("cuda"),
    ss_scale: float = 1.0,
) -> Tuple[Float[torch.Tensor, "B H W 3"], Float[torch.Tensor, "B H W 4"], Float[torch.Tensor, "B H W 1"]]:
    B = vertices.shape[0]
    ctx = dr.RasterizeCudaContext(device) if not use_opengl else dr.RasterizeGLContext(device)

    img_height_ss = int(img_height * ss_scale)
    img_width_ss = int(img_width * ss_scale)

    v_clip, _, _, _ = apply_view_projection_matrices(vertices, cam2world, proj_mat)
    rast_out, deriv = dr.rasterize(ctx, v_clip, faces, resolution=(img_height_ss, img_width_ss))

    z_clip = v_clip[..., 2:3]
    dmap, _ = dr.interpolate(z_clip.contiguous(), rast_out, faces)
    dmap = dr.antialias(dmap, rast_out, v_clip, faces)
    fg_mask = (rast_out[..., 3:4] > 0.0).float()
    dmap = dmap * fg_mask

    dmap = torch.flip(dmap, dims=[2])
    deriv = torch.flip(deriv, dims=[2])
    fg_mask = torch.flip(fg_mask, dims=[2])

    if ss_scale > 1.0:
        dmap = F.interpolate(dmap.permute(0, 3, 1, 2), (img_height, img_width), mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1)
        deriv = F.interpolate(deriv.permute(0, 3, 1, 2), (img_height, img_width), mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1)

    return dmap, deriv, fg_mask


# def transform_points_3d_to_2d(
#     vertices: Float[torch.Tensor, "B V 3"],
#     cam2world: Float[torch.Tensor, "B 4 4"],
#     proj_mat: Float[torch.Tensor, "B 4 4"],
#     img_height: int,
#     img_width: int,
#     device: torch.device = torch.device("cuda"),
# ) -> Float[torch.Tensor, "B V 2"]:
#     v_clip, _, _, _ = apply_view_projection_matrices(vertices, cam2world, proj_mat)
#     v_clip = v_clip / v_clip[..., 3:4].clamp(min=1e-8)
#     v_ndc = v_clip[..., :2]
#     x_img = (v_ndc[..., 0] + 1.0) * 0.5 * img_width
#     y_img = (1.0 - v_ndc[..., 1]) * 0.5 * img_height
#     return torch.stack([x_img, y_img], dim=-1)


def transform_points_3d_to_2d(
    vertices: Float[torch.Tensor, "B V 3"],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat:   Float[torch.Tensor, "B 4 4"],
    img_height: int,
    img_width:  int,
    device: torch.device = torch.device("cuda"),
    *,
    return_mask: bool = False,
    enforce_ndc_bounds: bool = False,
    zero_out_invalid: bool = True,
    eps: float = 1e-6,
) -> Union[Float[torch.Tensor, "B V 2"], Tuple[Float[torch.Tensor, "B V 2"], torch.Tensor]]:
    """
    Safe world->screen projection with visibility.
    - Finite by construction (perspective divide clamped by eps).
    - 'vis' marks points with w>eps (in front of camera) and finite pixels.
    - Optionally also require NDC bounds (|x|,|y|<=1) via enforce_ndc_bounds.
    - Optionally zero out invalid pixels so downstream code won't see huge outliers.

    Returns:
        uv_px: (B,V,2) pixel coords
        vis:   (B,V)   boolean mask (only if return_mask=True)
    """
    vertices = vertices.to(device)
    cam2world = cam2world.to(device)
    proj_mat  = proj_mat.to(device)

    # Assume apply_view_projection_matrices does: view = inv(cam2world); clip = proj @ view @ X
    v_clip, _, _, _ = apply_view_projection_matrices(vertices, cam2world, proj_mat)  # (B,V,4)

    w = v_clip[..., 3]                       # (B,V)
    ok_w = w > eps                           # strictly in front of camera

    # Perspective divide (safe)
    w_safe = w.clamp_min(eps).unsqueeze(-1)  # (B,V,1)
    v_ndc_xy = v_clip[..., :2] / w_safe      # (B,V,2) in NDC

    # NDC -> pixel
    x_img = (v_ndc_xy[..., 0] * 0.5 + 0.5) * img_width
    y_img = (1.0 - (v_ndc_xy[..., 1] * 0.5 + 0.5)) * img_height
    uv_px = torch.stack([x_img, y_img], dim=-1)  # (B,V,2)

    finite = torch.isfinite(uv_px).all(dim=-1)   # (B,V)
    vis = ok_w & finite

    if enforce_ndc_bounds:
        ndc_in = (v_ndc_xy.abs() <= 1.0).all(dim=-1)  # (B,V)
        vis = vis & ndc_in

    if zero_out_invalid:
        uv_px = torch.where(vis.unsqueeze(-1), uv_px, torch.zeros_like(uv_px))

    return (uv_px, vis) if return_mask else uv_px


def compute_vertex_depth(
    vertices: Float[torch.Tensor, "B V 3"],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat: Float[torch.Tensor, "B 4 4"],
    device: torch.device = torch.device("cuda"),
) -> Float[torch.Tensor, "B V 1"]:
    v_clip, _, _, _ = apply_view_projection_matrices(vertices, cam2world, proj_mat)
    return v_clip[..., 2:3]


def compute_visible_vertex_indices_batch(
    vertices: Float[torch.Tensor, "B V 3"],
    faces: Int[torch.Tensor, "B F 3"],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat: Float[torch.Tensor, "B 4 4"],
    img_height: int,
    img_width: int,
    use_opengl: bool = False,
    vn: Optional[Float[torch.Tensor, "B V 3"]] = None,
    device: torch.device = torch.device("cuda")
) -> Tuple[List[torch.Tensor], Int[torch.Tensor, "B V"]]:
    B = vertices.shape[0]
    ctx = dr.RasterizeCudaContext(device) if not use_opengl else dr.RasterizeGLContext(device)

    if vn is not None:
        vn = vn.to(device)

    v_clip, _, _, _ = apply_view_projection_matrices(vertices.to(device), cam2world.to(device), proj_mat.to(device), vn)
    vis_indices = []
    vis_masks = []

    for b in range(B):
        rast_out, _ = dr.rasterize(ctx, v_clip[b:b+1], faces[b], resolution=(img_height, img_width))
        pix_to_face = rast_out[0, ..., 3].long()
        visible_mask = pix_to_face > 0
        pix_to_face = torch.clamp(pix_to_face, 0, faces.shape[1] - 1)
        visible_faces = faces[b][pix_to_face[visible_mask]]
        visible_verts = torch.unique(visible_faces)

        vis_mask = torch.zeros(vertices.shape[1], dtype=torch.bool, device=device)
        vis_mask[visible_verts] = True

        vis_indices.append(visible_verts)
        vis_masks.append(vis_mask.unsqueeze(0))

    return vis_indices, torch.cat(vis_masks, dim=0)


def compute_visibility_mask(
    vertices: Float[torch.Tensor, "B V 3"],
    faces: Int[torch.Tensor, "B F 3"],
    cam2world: Float[torch.Tensor, "B 4 4"],
    proj_mat: Float[torch.Tensor, "B 4 4"],
    img_height: int,
    img_width: int,
    use_opengl: bool = False,
    vn: Optional[Float[torch.Tensor, "B V 3"]] = None,
    device: torch.device = torch.device("cuda")
) -> Float[torch.Tensor, "B V"]:
    _, vis_mask = compute_visible_vertex_indices_batch(
        vertices, faces, cam2world, proj_mat, img_height, img_width, use_opengl, vn, device
    )
    return vis_mask.float()
