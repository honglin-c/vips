"""
Discover ViPS samples on disk and prepare them for rendering.

A *sample* is one posed character, made of up to three files:

  * ``<individual>_rep_<r>_#0.obj``        posed mesh written by ``sample.generate``
  * ``<individual>_rep_<r>_mesh_#0.npz``   matching skeleton (``joints``, ``parents``)
  * ``reference_mesh/<individual>/*.glb|obj``  textured reference mesh, copied next to
    the samples by ``utils/render_npz_dir_to_png.py``

The rest pose uses the stems ``<individual>_tpose_mesh.{obj,npz}``. ``<individual>`` is the
object key of the character, e.g. ``Bear___000_00___0000``.

The reference mesh has the same vertices as the generated OBJ (in the same order), so its
UVs and texture can be transferred onto the posed mesh by vertex index. The result is an
OBJ + MTL + texture that Blender imports directly.
"""

import json
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from tqdm import tqdm

from transfer_uvs import transfer_uvs


@dataclass
class Sample:
    name: str                               # unique name, used for the output files
    individual_name: str                    # object key of the character
    pose_idx: Optional[int] = None          # repetition index, None for the rest pose
    ref_mesh_path: Optional[Path] = None    # textured reference mesh (GLB or OBJ)
    mesh_path: Optional[Path] = None        # posed mesh OBJ
    skeleton_path: Optional[Path] = None    # posed skeleton NPZ


# ---------------------------------------------------------------------------
# Sample discovery
# ---------------------------------------------------------------------------

_POSED_RE = re.compile(r"^(?P<individual>.+)_rep_(?P<rep>\d+)(?:_mesh)?_#(?P<idx>\d+)$")
_TPOSE_RE = re.compile(r"^(?P<individual>.+)_tpose_mesh$")


def _parse_stem(stem: str) -> Optional[Tuple[str, Optional[int], List[str]]]:
    """
    Parse a sample file stem.

    Returns (individual_name, pose_idx, candidate_stems) or None if the stem does not
    follow a known naming scheme. candidate_stems lists every stem the same sample may
    use for its OBJ / NPZ, since the OBJ and the NPZ written by ``sample.generate`` differ
    (``_rep_3_#0.obj`` vs ``_rep_3_mesh_#0.npz``).
    """
    m = _POSED_RE.fullmatch(stem)
    if m:
        ind, rep, idx = m.group("individual"), int(m.group("rep")), m.group("idx")
        return ind, rep, [f"{ind}_rep_{rep}_#{idx}", f"{ind}_rep_{rep}_mesh_#{idx}"]
    m = _TPOSE_RE.fullmatch(stem)
    if m:
        ind = m.group("individual")
        return ind, None, [f"{ind}_tpose_mesh"]
    return None


def _find_reference_mesh(sample_dir: Path, sample_root: Path, individual_name: str,
                         single_refmesh: bool = False) -> Optional[Path]:
    """
    Look for ``reference_mesh/<individual_name>/`` in sample_dir and its parents up to
    sample_root, and return the GLB (preferred) or OBJ inside it.

    With single_refmesh, the ``reference_mesh`` folder is expected to contain exactly one
    subfolder, which is used whatever its name.
    """
    search_dirs = [sample_dir] + [p for p in sample_dir.parents if sample_root in (p, *p.parents)]
    for d in search_dirs:
        ref_root = d / "reference_mesh"
        if not ref_root.is_dir():
            continue
        ref_dir = ref_root / individual_name
        if not ref_dir.is_dir() and single_refmesh:
            subdirs = [s for s in ref_root.iterdir() if s.is_dir()]
            if len(subdirs) != 1:
                raise ValueError(
                    f"--single_refmesh expects exactly one subfolder in {ref_root}, found {len(subdirs)}"
                )
            ref_dir = subdirs[0]
        if not ref_dir.is_dir():
            continue
        for pattern in ("0000.glb", "0000.obj", "*.glb", "*.obj"):
            matches = sorted(ref_dir.glob(pattern))
            if matches:
                return matches[0]
    return None


def read_sample(asset_path: Path, sample_root: Path, single_refmesh: bool = False) -> Optional[Sample]:
    """Build the Sample that the OBJ or NPZ at asset_path belongs to."""
    sample_dir = asset_path.parent
    parsed = _parse_stem(asset_path.stem)
    if parsed is None:
        return None
    individual_name, pose_idx, stems = parsed

    sample_name = f"{individual_name}_tpose" if pose_idx is None else f"{individual_name}_rep_{pose_idx}"

    mesh_path = next((sample_dir / f"{s}.obj" for s in stems if (sample_dir / f"{s}.obj").exists()), None)
    skeleton_path = next((sample_dir / f"{s}.npz" for s in stems if (sample_dir / f"{s}.npz").exists()), None)
    ref_mesh_path = _find_reference_mesh(sample_dir, sample_root, individual_name, single_refmesh)

    return Sample(
        name=sample_name,
        individual_name=individual_name,
        pose_idx=pose_idx,
        ref_mesh_path=ref_mesh_path,
        mesh_path=mesh_path,
        skeleton_path=skeleton_path,
    )


def read_samples(sample_root: Path, single_refmesh: bool = False, verbose: bool = True) -> List[Sample]:
    """Recursively collect all samples below sample_root (``reference_mesh`` folders are skipped)."""
    sample_dirs = [sample_root] + [
        d for d in sample_root.rglob("*") if d.is_dir() and "reference_mesh" not in d.parts
    ]

    samples: List[Sample] = []
    for sample_dir in (tqdm(sample_dirs, desc="Scanning for samples") if verbose else sample_dirs):
        seen = set()
        asset_paths = sorted(p for p in sample_dir.iterdir() if p.is_file() and p.suffix in (".obj", ".npz"))
        for asset_path in asset_paths:
            sample = read_sample(asset_path, sample_root, single_refmesh=single_refmesh)
            if sample is None:
                if verbose:
                    print(f"WARNING: skipping {asset_path} (unrecognized naming scheme)")
                continue
            key = (sample_dir, sample.name)
            if key in seen:
                continue
            seen.add(key)
            samples.append(sample)
    return samples


# ---------------------------------------------------------------------------
# UV / texture transfer onto the posed OBJ
# ---------------------------------------------------------------------------

def _count_obj_lines(path: Path, prefix: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for l in f if l.startswith(prefix))


def _extract_glb_texture(ref_glb: Path, out_dir: Path) -> Optional[Path]:
    """
    Extract the base-color texture of the first material of a GLB into out_dir.
    Returns the image path, or None if the GLB has no base-color texture.
    Parses the raw GLB chunks, since trimesh does not surface embedded images reliably.
    """
    with open(ref_glb, "rb") as f:
        raw = f.read()

    json_len = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20: 20 + json_len])

    images = gltf.get("images", [])
    materials = gltf.get("materials", [])
    if not images or not materials:
        return None
    tex_ref = materials[0].get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if tex_ref is None:
        return None
    textures = gltf.get("textures", [])
    if tex_ref["index"] >= len(textures):
        return None
    img_idx = textures[tex_ref["index"]].get("source", 0)
    if img_idx >= len(images):
        return None
    img_meta = images[img_idx]
    if "bufferView" not in img_meta:
        return None

    bin_start = 20 + json_len
    bin_len = struct.unpack_from("<I", raw, bin_start)[0]
    bin_data = raw[bin_start + 8: bin_start + 8 + bin_len]

    bv = gltf["bufferViews"][img_meta["bufferView"]]
    offset, length = bv.get("byteOffset", 0), bv["byteLength"]
    ext = "jpg" if "jpeg" in img_meta.get("mimeType", "image/png") else "png"
    out_img = out_dir / f"material_0.{ext}"
    with open(out_img, "wb") as f:
        f.write(bin_data[offset: offset + length])
    return out_img


def _apply_vertex_uvs(gen_obj: Path, uvs_ordered: List[Tuple[float, float]], out_obj: Path) -> None:
    """
    Copy gen_obj to out_obj with one UV per vertex: ``vt`` lines are inserted after the
    last ``v`` line and faces are rewritten as ``f v/v v/v v/v`` so that UV index == vertex index.
    """
    with open(gen_obj, "r", encoding="utf-8") as f:
        src_lines = f.readlines()

    v_indices = [i for i, l in enumerate(src_lines) if l.startswith("v ")]
    if not v_indices:
        raise ValueError(f"No vertex lines in {gen_obj}")
    if len(uvs_ordered) != len(v_indices):
        raise ValueError(f"UV count {len(uvs_ordered)} != vertex count {len(v_indices)} in {gen_obj.name}")
    last_v_line = v_indices[-1]

    out_lines = []
    for i, line in enumerate(src_lines):
        if line.startswith(("vt ", "mtllib ", "usemtl ")):
            continue
        if line.startswith("f "):
            tokens = line.strip().split()
            line = "f " + " ".join(f"{t.split('/')[0]}/{t.split('/')[0]}" for t in tokens[1:]) + "\n"
        out_lines.append(line)
        if i == last_v_line:
            out_lines.extend(f"vt {u:.6f} {v:.6f}\n" for u, v in uvs_ordered)

    with open(out_obj, "w", encoding="utf-8") as f:
        f.writelines(out_lines)


def _prepend_material_lines(obj_path: Path, material_lines: List[str]) -> None:
    with open(obj_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    first_v = next(i for i, l in enumerate(lines) if l.startswith("v "))
    with open(obj_path, "w", encoding="utf-8") as f:
        f.writelines(lines[:first_v] + material_lines + lines[first_v:])


def transfer_uvs_from_glb(ref_glb: Path, gen_obj: Path, out_path: Path) -> bool:
    """
    Transfer per-vertex UVs from the reference GLB onto gen_obj and write out_path.
    The embedded base-color texture, if any, is extracted next to out_path together with
    a minimal MTL. Returns True if a texture was found.
    """
    scene = trimesh.load(str(ref_glb), process=False)
    geom = list(scene.geometry.values())[0] if hasattr(scene, "geometry") else scene
    uvs = geom.visual.uv
    if uvs is None:
        raise ValueError(f"No UVs found in {ref_glb}")

    out_dir = out_path.parent
    _apply_vertex_uvs(gen_obj, [(float(u), float(v)) for u, v in uvs], out_path)

    tex_path = _extract_glb_texture(ref_glb, out_dir)
    if tex_path is None:
        return False

    mtl_name = out_path.stem + ".mtl"
    with open(out_dir / mtl_name, "w", encoding="utf-8") as f:
        f.write("newmtl material_0\n")
        f.write(f"map_Kd {tex_path.name}\n")
    _prepend_material_lines(out_path, [f"mtllib {mtl_name}\n", "usemtl material_0\n"])
    return True


def transfer_uvs_from_obj(ref_obj: Path, gen_obj: Path, out_path: Path) -> None:
    """
    Transfer UVs and material from a reference OBJ onto gen_obj and write out_path.

    If the face count matches, the reference faces (with their UV indices) are copied
    verbatim. Otherwise a per-vertex UV is looked up through the reference faces and
    applied by vertex index. MTL and texture files are copied next to out_path.
    """
    ref_v, ref_f = _count_obj_lines(ref_obj, "v "), _count_obj_lines(ref_obj, "f ")
    gen_v, gen_f = _count_obj_lines(gen_obj, "v "), _count_obj_lines(gen_obj, "f ")
    if ref_v != gen_v:
        raise ValueError(f"Vertex count mismatch: ref {ref_v} != gen {gen_v} for {gen_obj.name}")

    if ref_f == gen_f:
        transfer_uvs(ref_obj, gen_obj, out_path=out_path, no_copy_material=False)
    else:
        with open(ref_obj, "r", encoding="utf-8") as f:
            ref_lines = f.readlines()
        vt_coords = [tuple(map(float, l.split()[1:3])) for l in ref_lines if l.startswith("vt ")]
        if not vt_coords:
            raise ValueError(f"No UV coordinates in reference OBJ: {ref_obj}")

        v_to_uv: Dict[int, Tuple[float, float]] = {}
        for l in ref_lines:
            if not l.startswith("f "):
                continue
            for tok in l.strip().split()[1:]:
                parts = tok.split("/")
                vi = int(parts[0]) - 1
                vti = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else vi
                v_to_uv.setdefault(vi, vt_coords[vti])
        _apply_vertex_uvs(gen_obj, [v_to_uv.get(i, (0.0, 0.0)) for i in range(ref_v)], out_path)

        material_lines = [l for l in ref_lines if l.startswith(("mtllib ", "usemtl "))]
        if material_lines:
            _prepend_material_lines(out_path, material_lines)

    # Copy MTL + textures next to the output so that relative paths resolve.
    out_dir = out_path.parent
    for item in ref_obj.parent.iterdir():
        if item.is_file() and item.suffix.lower() in (".mtl", ".jpg", ".jpeg", ".png"):
            if not (out_dir / item.name).exists():
                shutil.copy2(item, out_dir / item.name)
        elif item.is_dir() and item.name.endswith("_textures"):
            if not (out_dir / item.name).exists():
                shutil.copytree(item, out_dir / item.name)


def write_sample_obj(sample: Sample, output_path: Path) -> bool:
    """
    Write the posed mesh of sample to output_path as an OBJ ready for Blender.
    UVs and textures are taken from the reference mesh when one is available; otherwise
    the mesh is copied as-is. Returns True if the written OBJ references a texture.
    """
    if sample.mesh_path is None:
        raise ValueError(f"Sample {sample.name} has no mesh")
    if sample.ref_mesh_path is None:
        shutil.copy2(sample.mesh_path, output_path)
        return False
    suffix = sample.ref_mesh_path.suffix.lower()
    if suffix == ".glb":
        return transfer_uvs_from_glb(sample.ref_mesh_path, sample.mesh_path, output_path)
    if suffix == ".obj":
        transfer_uvs_from_obj(sample.ref_mesh_path, sample.mesh_path, output_path)
        return True
    raise ValueError(f"Unrecognized reference mesh format: {sample.ref_mesh_path.name}")


def write_sample_glb(sample: Sample, output_path: Path, override_glossiness: Optional[float] = None) -> Path:
    """
    Export the posed mesh of sample as a textured GLB.

    UVs, normals and the material are taken from the reference mesh by face
    correspondence; vertices that carry several UVs or normals are split. Degenerate
    faces of the posed mesh are dropped first so that the face lists line up.
    """
    if sample.mesh_path is None:
        raise ValueError(f"Sample {sample.name} has no mesh")
    if sample.ref_mesh_path is None:
        raise ValueError(f"Sample {sample.name} has no reference mesh, cannot transfer UVs")

    def _first_geometry(loaded):
        return list(loaded.geometry.values())[0] if hasattr(loaded, "geometry") else loaded

    target = _first_geometry(trimesh.load(str(sample.mesh_path), process=False))
    ref = _first_geometry(trimesh.load(str(sample.ref_mesh_path), process=False))

    target_faces = target.faces.copy()
    keep = ~((target_faces[:, 0] == target_faces[:, 1]) & (target_faces[:, 1] == target_faces[:, 2]))
    n_degenerate = int((~keep).sum())
    target_faces = target_faces[keep]
    if n_degenerate:
        print(f"Removed {n_degenerate} degenerate faces from {sample.mesh_path.name}")
    if len(ref.faces) != len(target_faces):
        raise ValueError(
            f"Face count mismatch: ref has {len(ref.faces)} faces, target has {len(target_faces)}"
        )
    if getattr(ref.visual, "uv", None) is None:
        raise ValueError(f"No UVs found in reference mesh: {sample.ref_mesh_path}")

    ref_uv, ref_faces = ref.visual.uv, ref.faces
    ref_normals = ref.vertex_normals if ref.vertex_normals is not None else None

    corner_map: Dict[tuple, int] = {}
    new_vertices, new_faces, new_uvs, new_normals = [], [], [], []
    for face_idx in range(len(target_faces)):
        new_face = []
        for corner in range(3):
            tv, rv = target_faces[face_idx, corner], ref_faces[face_idx, corner]
            uv = ref_uv[rv]
            normal = ref_normals[rv] if ref_normals is not None else None
            key = (tv, tuple(uv), None if normal is None else tuple(normal))
            if key not in corner_map:
                corner_map[key] = len(new_vertices)
                new_vertices.append(target.vertices[tv])
                new_uvs.append(uv)
                if normal is not None:
                    new_normals.append(normal)
            new_face.append(corner_map[key])
        new_faces.append(new_face)

    out_mesh = trimesh.Trimesh(vertices=np.array(new_vertices), faces=np.array(new_faces), process=False)
    if ref_normals is not None:
        out_mesh.vertex_normals = np.array(new_normals)

    material = getattr(ref.visual, "material", None)
    if material is not None and override_glossiness is not None:
        material.glossiness = override_glossiness
    out_mesh.visual = trimesh.visual.TextureVisuals(uv=np.array(new_uvs), material=material)

    print(f"UV transfer: {len(target.vertices)} -> {len(new_vertices)} vertices after splitting")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_mesh.export(str(output_path), file_type="glb")
    return output_path
