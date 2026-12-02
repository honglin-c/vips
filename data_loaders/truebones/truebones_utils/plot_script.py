import gc
import os
from pathlib import Path

import matplotlib
import matplotlib.cm as cm
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image, ImageDraw, ImageFont

matplotlib.use('Agg')  # Safe non-GUI backend


def _make_xyz_axis(origin=np.zeros(3), axis_length=0.1):
    """Create a small XYZ axis LineSet at a given origin."""
    points = np.array([
        origin,
        origin + np.array([axis_length, 0, 0]),  # X
        origin + np.array([0, axis_length, 0]),  # Y
        origin + np.array([0, 0, axis_length])   # Z
    ])
    lines = np.array([[0, 1], [0, 2], [0, 3]])
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # RGB = XYZ
    axis = o3d.geometry.LineSet()
    axis.points = o3d.utility.Vector3dVector(points)
    axis.lines = o3d.utility.Vector2iVector(lines)
    axis.colors = o3d.utility.Vector3dVector(colors)
    return axis


# ----------------------------
# plotting textured meshes (for generated poses during sampling)


def _load_glb_trimesh_vertices(glb_path: str) -> np.ndarray:
    """
    Return GLB vertices in TRIMESH vertex order.
    """
    m = trimesh.load(str(glb_path), force="scene", process=False, maintain_order=True)
    if isinstance(m, trimesh.Scene):
        geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"No trimesh geometry in scene: {glb_path}")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(m, trimesh.Trimesh):
        mesh = m
    else:
        raise ValueError(f"Unsupported trimesh type: {type(m)} for {glb_path}")
    return np.asarray(mesh.vertices, dtype=np.float64)


def _get_meshinfo_material(model, mesh_info):
    mat_idx = None
    for attr in ("material_idx", "material_index", "material_id"):
        if hasattr(mesh_info, attr):
            try:
                mat_idx = int(getattr(mesh_info, attr))
                break
            except Exception:
                pass

    if mat_idx is not None and 0 <= mat_idx < len(model.materials):
        return model.materials[mat_idx]
    if len(model.materials) > 0:
        return model.materials[0]

    m = o3d.visualization.rendering.MaterialRecord()
    m.shader = "defaultLit"
    try:
        m.base_color = [1, 1, 1, 1]
    except Exception:
        pass
    return m


def _build_nn_perm(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """
    For each src point, return nearest neighbor index into tgt_pts.
    src_pts: (Ns,3)
    tgt_pts: (Nt,3)
    returns: perm (Ns,)
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(tgt_pts)
    kdt = o3d.geometry.KDTreeFlann(pcd)

    perm = np.empty((src_pts.shape[0],), dtype=np.int64)
    for i in range(src_pts.shape[0]):
        _, idxs, _ = kdt.search_knn_vector_3d(src_pts[i], 1)
        perm[i] = int(idxs[0])
    return perm


def _load_obj_keep_position_vertices(obj_path: str):
    """
    Load OBJ while keeping the original position-vertex list (the 'v' lines).
    This avoids Open3D's vertex-splitting behavior (UV seams / normals) that can
    inflate vertex counts (e.g., 3785 -> 17086).

    Returns:
      V: (Nv, 3) float64
      F: (Nf, 3) int64               (0-based position vertex indices)
      tri_uvs: (3*Nf, 2) float64|None  per-triangle-vertex UVs for Open3D
    """
    V = []
    VT = []
    F = []
    F_vt = []

    def _parse_face_token(tok: str):
        # tok formats: v, v/vt, v//vn, v/vt/vn
        parts = tok.split("/")
        vi = int(parts[0])
        vti = int(parts[1]) if len(parts) >= 2 and parts[1] != "" else None
        return vi, vti

    def _fix_index(i: int, n: int) -> int:
        # OBJ indices: 1-based; negative indices are relative to end
        return (i - 1) if i > 0 else (n + i)

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            line = line.strip()
            if not line:
                continue

            if line.startswith("v "):
                parts = line.split()
                # v x y z
                V.append([float(parts[1]), float(parts[2]), float(parts[3])])

            elif line.startswith("vt "):
                parts = line.split()
                # vt u v [w]
                VT.append([float(parts[1]), float(parts[2])])

            elif line.startswith("f "):
                toks = line.split()[1:]
                parsed = [_parse_face_token(t) for t in toks]

                # fan triangulate polygons
                for i in range(1, len(parsed) - 1):
                    tri = [parsed[0], parsed[i], parsed[i + 1]]

                    vis = []
                    vtis = []
                    for vi, vti in tri:
                        vis.append(_fix_index(vi, len(V)))
                        if vti is None:
                            vtis.append(None)
                        else:
                            vtis.append(_fix_index(vti, len(VT)))

                    F.append(vis)
                    F_vt.append(vtis)

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)

    if len(VT) == 0:
        tri_uvs = None
    else:
        VT = np.asarray(VT, dtype=np.float64)
        uv_list = []
        for vtis in F_vt:
            for vti in vtis:
                if vti is None or vti < 0 or vti >= len(VT):
                    uv_list.append([0.0, 0.0])
                else:
                    uv_list.append(VT[vti].tolist())
        tri_uvs = np.asarray(uv_list, dtype=np.float64)

    return V, F, tri_uvs


def _build_o3d_mesh_with_uv(V: np.ndarray, F: np.ndarray, tri_uvs: None):
    """
    Build an Open3D TriangleMesh from position vertices + faces.
    Optionally attach per-triangle-vertex UVs for texturing.
    """
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(V.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(F.astype(np.int32))

    # normals for shading
    mesh.compute_vertex_normals()

    if tri_uvs is not None:
        # Open3D expects triangle_uvs length == 3 * num_triangles
        mesh.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs.astype(np.float64))

    return mesh


class _DonorCache:
    """
    Cache donor TriangleMesh + material + Open3D->tri vertex mapping per mesh_path.

    Key behavior:
    - For .glb/.gltf: keep existing logic (Open3D mesh vs trimesh vertex list)
    - For .obj: DO NOT trust Open3D's vertex count (it may split vertices on seams).
      Instead:
        * Use read_triangle_model() only to obtain materials/textures
        * Parse OBJ ourselves to keep original 'v' vertex count
        * Build an Open3D TriangleMesh from (V,F,UV)
        * Use identity mapping (Open3D verts == parsed verts)
    """
    def __init__(self):
        self._cache = {}

    def get(self, mesh_path: str):
        mesh_path = str(mesh_path)
        if mesh_path in self._cache:
            return self._cache[mesh_path]

        mp = Path(mesh_path)
        if not mp.is_file():
            raise FileNotFoundError(mesh_path)

        ext = mp.suffix.lower()

        # We still load the model to get materials/textures consistently.
        model = o3d.io.read_triangle_model(str(mp))
        if len(model.meshes) == 0:
            raise RuntimeError(f"read_triangle_model returned 0 meshes: {mesh_path}")

        mi = model.meshes[0]
        donor_mat = _get_meshinfo_material(model, mi)

        if ext == ".obj":
            # Geometry: keep original position vertices (e.g., 3785).
            V_tri, F_tri, tri_uvs = _load_obj_keep_position_vertices(str(mp))
            donor_mesh = _build_o3d_mesh_with_uv(V_tri, F_tri, tri_uvs)

            # Since donor_mesh was built from V_tri directly, vertex identity is 1:1.
            perm_o3d_to_tri = np.arange(V_tri.shape[0], dtype=np.int64)

            self._cache[mesh_path] = (donor_mesh, donor_mat, perm_o3d_to_tri, V_tri.shape[0])
            return self._cache[mesh_path]

        # Default path: glb/gltf (and anything else you previously supported)
        donor_mesh = mi.mesh
        V_o3d = np.asarray(donor_mesh.vertices, dtype=np.float64)

        # Your existing function (despite the name) that loads the "trimesh vertex list"
        V_tri = _load_glb_trimesh_vertices(mesh_path).astype(np.float64)

        if V_o3d.shape[0] != V_tri.shape[0]:
            raise ValueError(
                f"Vertex count mismatch Open3D vs trimesh for {mesh_path}: "
                f"{V_o3d.shape[0]} vs {V_tri.shape[0]}"
            )

        perm_o3d_to_tri = _build_nn_perm(V_o3d, V_tri)

        self._cache[mesh_path] = (donor_mesh, donor_mat, perm_o3d_to_tri, V_tri.shape[0])
        return self._cache[mesh_path]


_DONOR_CACHE = _DonorCache()

def plot_textured_mesh_only(
    *,
    vertices_trimesh_order: np.ndarray,  # NPZ vertices (trimesh order)
    mesh_path: str,                      # donor GLB (for UV/material)
    save_path: str,
    title: str = "Textured Mesh",
    width: int = 720,
    height: int = 720,
    brightness: float = 1.4,            # NEW: >1.0 makes the render slightly brighter
):
    """
    Renders textured mesh ONLY (no skeleton), writing save_path.

    Assumes vertices_trimesh_order are in the SAME vertex order as trimesh loads the GLB.
    We remap into Open3D TriangleModel vertex order using a cached Open3D->trimesh mapping.
    """
    import os, gc
    import numpy as np
    import open3d as o3d
    from PIL import Image, ImageDraw, ImageFont

    vertices_trimesh_order = np.asarray(vertices_trimesh_order, dtype=np.float64)
    mesh_path = str(mesh_path)

    donor_mesh, donor_mat, perm_o3d_to_tri, tri_V = _DONOR_CACHE.get(mesh_path)

    if vertices_trimesh_order.shape[0] != tri_V:
        raise ValueError(f"NPZ V={vertices_trimesh_order.shape[0]} but trimesh GLB V={tri_V} for {mesh_path}")

    # remap into Open3D order
    V_o3d_new = vertices_trimesh_order[perm_o3d_to_tri]

    # clone donor and overwrite ONLY vertices
    mesh = o3d.geometry.TriangleMesh(donor_mesh)
    mesh.vertices = o3d.utility.Vector3dVector(V_o3d_new)
    mesh.compute_vertex_normals()

    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = float(np.linalg.norm(bbox.get_extent()))
    cam_offset = np.array([0.4, 0.05, 0.5], dtype=np.float64)
    cam_offset = cam_offset / (np.linalg.norm(cam_offset) + 1e-12) * 1.01 * extent
    cam_pos = center + cam_offset

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])

    # --- lighting (slightly brighter) ---
    # Keep your original lighting, but scale up intensities a bit.
    # brightness=1.12 means ~12% brighter.
    b = float(brightness)
    if b <= 0:
        b = 1.0

    sun_intensity = 100000 * b
    indirect_intensity = 50000 * b

    scene.scene.set_sun_light(
        direction=[-0.5, -0.866, -0.5],
        intensity=sun_intensity,
        color=[1, 1, 1],
    )
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(indirect_intensity)

    scene.add_geometry("mesh", mesh, donor_mat)
    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img_o3d = renderer.render_to_image()

    tmp = save_path + "_raw.png"
    o3d.io.write_image(tmp, img_o3d, 9)

    img = Image.open(tmp)

    # Optional: a tiny post-brighten to compensate for tone mapping differences.
    # This is mild and only kicks in if brightness > 1.
    if b > 1.0:
        try:
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(img).enhance(1.0 + (b - 1.0) * 0.35)
        except Exception:
            pass

    draw = ImageDraw.Draw(img)
    W, _H = img.size
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except Exception:
        font = ImageFont.load_default()

    try:
        bbox_t = draw.textbbox((0, 0), title, font=font)
        text_w = bbox_t[2] - bbox_t[0]
    except Exception:
        text_w, _ = font.getsize(title)

    draw.text(((W - text_w) / 2, 10), title, fill=(0, 0, 0), font=font)
    img.save(save_path)
    os.remove(tmp)

    try:
        renderer.release_resources()
    except AttributeError:
        try:
            renderer.scene.clear_geometry()
        except Exception:
            pass
        del renderer
    gc.collect()


# ===========================================================
#  Single Mesh + Skeleton
# ===========================================================
def plot_mesh_with_skeleton(vertices, faces, joints, parents, save_path, title="Mesh with Skeleton", width=720, height=720, mesh_color=[0.4, 0.6, 1.0, 0.6]):
    # fix change-in-place issues for joints
    joints = joints.copy()

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()

    # Skeleton lines
    skeleton_lines = np.array([[p, j] for j, p in enumerate(parents) if p >= 0])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(joints)
    line_set.lines = o3d.utility.Vector2iVector(skeleton_lines)
    line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in skeleton_lines])

    # ---- Joint colors by order ----
    cmap = cm.get_cmap('viridis')
    n_joints = len(joints)
    colors = [cmap(i / max(1, n_joints - 1))[:3] for i in range(n_joints)]

    # ---- Joint spheres ----
    bbox = mesh.get_axis_aligned_bounding_box()
    extent = np.linalg.norm(bbox.get_extent())
    sphere_radius = 0.01 * extent
    joint_spheres = []
    for i, joint in enumerate(joints):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        s.translate(joint)
        s.paint_uniform_color(colors[i])
        joint_spheres.append(s)

    # Camera setup
    center = bbox.get_center()
    cam_offset = np.array([0.4, 0.05, 0.5])
    cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * extent
    cam_pos = center + cam_offset

    # Renderer
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5], intensity=100000, color=[1, 1, 1])
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(50000)

    # Mesh material
    mesh_mat = o3d.visualization.rendering.MaterialRecord()
    mesh_mat.shader = "defaultLitTransparency"
    mesh_mat.base_color = mesh_color
    mesh_mat.base_roughness = 0.5
    scene.add_geometry("mesh", mesh, mesh_mat)

    # Skeleton material
    skel_mat = o3d.visualization.rendering.MaterialRecord()
    skel_mat.shader = "unlitLine"
    skel_mat.line_width = 2.0
    scene.add_geometry("skeleton", line_set, skel_mat)

    # Joints
    joint_mat = o3d.visualization.rendering.MaterialRecord()
    joint_mat.shader = "defaultUnlit"
    joint_mat.base_color = [1.0, 0.0, 0.0, 1.0]
    for i, s in enumerate(joint_spheres):
        scene.add_geometry(f"joint_{i}", s, joint_mat)

    # Axis in bottom-right corner
    bbox_min, bbox_max = bbox.get_min_bound(), bbox.get_max_bound()
    corner_origin = bbox_min + np.array([0.8, 0.05, 0.8]) * (bbox_max - bbox_min)
    axis_length = 0.08 * np.linalg.norm(bbox_max - bbox_min)
    axis = _make_xyz_axis(corner_origin, axis_length)
    axis_mat = o3d.visualization.rendering.MaterialRecord()
    axis_mat.shader = "unlitLine"
    scene.add_geometry("axis", axis, axis_mat)

    # Camera
    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img_o3d = renderer.render_to_image()

    # Save raw render temporarily
    temp_path = save_path + "_raw.png"
    o3d.io.write_image(temp_path, img_o3d, 9)

    # ---- ✨ Add title using PIL ----
    img = Image.open(temp_path)
    draw = ImageDraw.Draw(img)
    W, H = img.size

    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except:
        font = ImageFont.load_default()

    # --- Cross-version text size ---
    try:
        # Pillow ≥ 8.0 (recommended)
        bbox = draw.textbbox((0, 0), title, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:
        # Pillow < 8.0 fallback
        text_w, text_h = font.getsize(title)
    draw.text(((W - text_w) / 2, 10), title, fill=(0, 0, 0), font=font)

    img.save(save_path)
    os.remove(temp_path)

    print(f"[Render] Saved mesh+skeleton+axis with title to: {save_path}")

    # --- 🔧 cleanup (version-safe) ---
    try:
        # Newer versions (0.18+)
        renderer.release_resources()
    except AttributeError:
        # Older versions: manually clear scene and delete
        if hasattr(renderer, "scene"):
            try:
                renderer.scene.clear_geometry()
            except Exception:
                pass
        del renderer

    gc.collect()


# ===========================================================
#  Two Meshes + Skeleton
# ===========================================================
def plot_two_meshes_with_skeleton(vertices1, faces1, joints, parents, vertices2, faces2, save_path, title="Two Meshes with Skeleton", width=720, height=720):
    # fix change-in-place issues for joints
    joints = joints.copy()

    def _is_valid(v):
        return (
            isinstance(v, np.ndarray)
            and v.ndim == 2
            and v.shape[1] == 3
            and v.shape[0] > 0
            and np.isfinite(v).all()
        )

    def _fix_degenerate(v):
        if not _is_valid(v):
            return None
        extent = v.max(axis=0) - v.min(axis=0)
        if np.linalg.norm(extent) < 1e-8:
            # All points identical → perturb slightly
            v = v + np.random.normal(scale=1e-4, size=v.shape)
        return v

    # ---- Sanitize inputs ----
    vertices1 = _fix_degenerate(vertices1)
    vertices2 = _fix_degenerate(vertices2)
    joints = _fix_degenerate(joints)
    if vertices1 is None or vertices2 is None or joints is None:
        print(f"[WARN] Skipping invalid visualization at {save_path}")
        return

    mesh1 = o3d.geometry.TriangleMesh()
    mesh1.vertices = o3d.utility.Vector3dVector(vertices1.astype(np.float64))
    mesh1.triangles = o3d.utility.Vector3iVector(faces1.astype(np.int32))
    mesh1.compute_vertex_normals()

    mesh2 = o3d.geometry.TriangleMesh()
    mesh2.vertices = o3d.utility.Vector3dVector(vertices2.astype(np.float64))
    mesh2.triangles = o3d.utility.Vector3iVector(faces2.astype(np.int32))
    mesh2.compute_vertex_normals()

    skeleton_lines = np.array([[p, j] for j, p in enumerate(parents) if p >= 0])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(joints.astype(np.float64))
    line_set.lines = o3d.utility.Vector2iVector(skeleton_lines)
    line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in skeleton_lines])

    # ---- Joint spheres (colored by order) ----
    cmap = cm.get_cmap('viridis')
    n_joints = len(joints)
    joint_colors = [cmap(i / max(1, n_joints - 1))[:3] for i in range(n_joints)]

    all_verts = np.vstack([vertices1, vertices2])
    bbox_all = o3d.geometry.AxisAlignedBoundingBox.create_from_points(
        o3d.utility.Vector3dVector(all_verts)
    )
    extent = np.linalg.norm(bbox_all.get_extent())
    sphere_radius = 0.01 * extent

    joint_spheres = []
    for i, joint in enumerate(joints):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        s.translate(joint)
        s.paint_uniform_color(joint_colors[i])
        joint_spheres.append(s)

    center = joints.mean(axis=0)
    total_extent = np.linalg.norm(all_verts.max(axis=0) - all_verts.min(axis=0))
    cam_offset = np.array([0.4, 0.05, 0.5])
    cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * total_extent
    cam_pos = center + cam_offset

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5], intensity=100000, color=[1, 1, 1])
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(50000)

    # Mesh materials
    mat1 = o3d.visualization.rendering.MaterialRecord()
    mat1.shader = "defaultLitTransparency"
    mat1.base_color = [0.4, 0.6, 1.0, 0.6]
    scene.add_geometry("mesh1", mesh1, mat1)

    mat2 = o3d.visualization.rendering.MaterialRecord()
    mat2.shader = "defaultLitTransparency"
    mat2.base_color = [1.0, 0.5, 0.0, 0.6]
    scene.add_geometry("mesh2", mesh2, mat2)

    # Skeleton + joints
    skel_mat = o3d.visualization.rendering.MaterialRecord()
    skel_mat.shader = "unlitLine"
    skel_mat.line_width = 2.0
    scene.add_geometry("skeleton", line_set, skel_mat)

    joint_mat = o3d.visualization.rendering.MaterialRecord()
    joint_mat.shader = "defaultUnlit"
    joint_mat.base_color = [1.0, 0.0, 0.0, 1.0]
    for i, s in enumerate(joint_spheres):
        scene.add_geometry(f"joint_{i}", s, joint_mat)

    # Axis at bottom-right corner of bounding box
    bbox_min, bbox_max = bbox_all.get_min_bound(), bbox_all.get_max_bound()
    corner_origin = bbox_min + np.array([0.8, 0.05, 0.8]) * (bbox_max - bbox_min)
    axis_length = 0.08 * np.linalg.norm(bbox_max - bbox_min)
    axis = _make_xyz_axis(corner_origin, axis_length)
    axis_mat = o3d.visualization.rendering.MaterialRecord()
    axis_mat.shader = "unlitLine"
    scene.add_geometry("axis", axis, axis_mat)

    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = renderer.render_to_image()
    o3d.io.write_image(save_path, img, 9)
    print(f"[Render] Saved two-mesh+axis visualization to: {save_path}")

    # --- 🔧 cleanup (version-safe) ---
    try:
        # Newer versions (0.18+)
        renderer.release_resources()
    except AttributeError:
        # Older versions: manually clear scene and delete
        if hasattr(renderer, "scene"):
            try:
                renderer.scene.clear_geometry()
                renderer.scene.clear_lights()
            except Exception:
                pass
        del renderer

    gc.collect()

