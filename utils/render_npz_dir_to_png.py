#!/usr/bin/env python3
# utils/render_npz_dir_to_png.py

"""
Render all .npz files under a directory to PNGs.

Writes TWO images per NPZ:
  1) <stem>_tex.png : textured mesh ONLY (no skeleton) using donor GLB/OBJ from NPZ['mesh_path']
  2) <stem>.png     : semi-transparent mesh + skeleton using:
        from data_loaders.truebones.truebones_utils.plot_script import plot_mesh_with_skeleton

NPZ format expected:
  - vertices: (V,3) float
  - faces:    (F,3) int (0-based)
  - joints:   (J,3) float
  - parents:  (J,)  int
  - mesh_path: str (absolute OR dataset_root-relative)

Resolution policy:
  1) If mesh_path is absolute and exists -> use it.
  2) Else if --dataset_root is provided, try dataset_root / mesh_path -> use it if exists.
  Otherwise, skip textured rendering (still render mesh+skeleton).

Reference mesh copying policy (fixed to match your example):
  - Put reference meshes under:
        <REF_ROOT>/reference_mesh/<object_id>/
    where REF_ROOT is:
        - --out_dir if provided
        - else the NPZ's parent directory (same place PNGs go when no out_dir)

  - object_id must be EXACTLY:
        "<ObjectName>___<video>___<frame>"
    even when stem includes rep/tpose/etc.
    Example:
        "Puppy___000___0000_rep_7_mesh_#0" -> "Puppy___000___0000"
        "Puppy___000___0000_tpose_mesh"    -> "Puppy___000___0000"

  - Copy reference mesh ONLY ONCE per object_id (so rep/tpose won't duplicate).

  - If mesh_path is .glb/.gltf: copy ONLY that file.
  - If mesh_path is .obj:
      * copy the .obj
      * copy "<obj_stem>_textures/" folder if it exists next to the OBJ
        (e.g. .../sam3d/0000.obj -> .../sam3d/0000_textures/)
      * also best-effort copy referenced .mtl / map_* textures when found
"""

import argparse
import re
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from data_loaders.truebones.truebones_utils.plot_script import (
    plot_mesh_with_skeleton,
    plot_textured_mesh_only,
)


def _as_numpy(a):
    return np.asarray(a)


def _npz_get_str(data, key: str) -> str:
    if key not in data:
        return ""
    x = data[key]
    if isinstance(x, np.ndarray) and x.shape == ():
        x = x.item()
    return str(x).strip()


def iter_npz_files(in_dir: Path, recursive: bool):
    if recursive:
        yield from in_dir.rglob("*.npz")
    else:
        yield from in_dir.glob("*.npz")


def resolve_mesh_path_simple(mesh_path_raw: str, dataset_root: Optional[Path]) -> Optional[Path]:
    s = (mesh_path_raw or "").strip()
    if not s:
        return None

    p = Path(s).expanduser()

    # (1) absolute only
    if p.is_absolute():
        return p if p.is_file() else None

    # (2) dataset_root / relative
    if dataset_root is not None:
        cand = (dataset_root / p).expanduser()
        if cand.is_file():
            return cand

    return None


_FRAME_RE = re.compile(r"^(\d+)")
_REST_FRAME_RE = re.compile(r"^(rest\d+)")


def _object_id_from_stem(stem: str) -> str:
    """
    Extract ONLY "<ObjectName>___<video>___<frame>" from NPZ stem.

    Works for stems like:
      "Puppy___000___0000_rep_7_mesh_#0" -> "Puppy___000___0000"
      "Puppy___000___0000_tpose_mesh"   -> "Puppy___000___0000"
      "BrownBear___000___0000_rep_0_#0" -> "BrownBear___000___0000"

    Implementation detail:
      split into 3 parts with maxsplit=2 so the 3rd part can contain underscores.
      then take leading digits from the 3rd part as <frame>.
    """
    parts = stem.split("___", 2)
    if len(parts) < 3:
        return stem

    obj, vid, rest = parts[0], parts[1], parts[2]
    m = _REST_FRAME_RE.match(rest)
    if m:
        frame = m.group(1)
        return f"{obj}___{vid}___{frame}"

    m = _FRAME_RE.match(rest)
    if m:
        frame = m.group(1)
        return f"{obj}___{vid}___{frame}"

    # fallback (should be rare)
    return f"{obj}___{vid}___{rest}"


def _copy_mesh_for_reference(mesh_path: Path, ref_root: Path, object_id: str) -> Optional[str]:
    """
    Copy the source mesh into:
        <ref_root>/reference_mesh/<object_id>/
    """
    src = Path(mesh_path)
    if not src.exists():
        print(f"[copy_mesh] WARNING: mesh_path does not exist: {src}")
        return None

    out_dir = (Path(ref_root) / "reference_mesh" / object_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = src.suffix.lower()

    def copy_file(p: Optional[Path]):
        if p is None:
            return
        p = Path(p)
        if not p.exists() or not p.is_file():
            return
        dst = out_dir / p.name
        if dst.exists():
            return
        shutil.copy2(str(p), str(dst))

    def copy_dir(src_dir: Path, dst_dir: Path):
        if not src_dir.exists() or not src_dir.is_dir():
            return
        if dst_dir.exists():
            return
        shutil.copytree(str(src_dir), str(dst_dir), dirs_exist_ok=False)

    if ext in {".glb", ".gltf"}:
        copy_file(src)
        return str(out_dir / src.name)

    if ext == ".obj":
        copy_file(src)

        obj_dir = src.parent

        # A) Copy "<stem>_textures/" folder next to OBJ
        tex_dir_guess = obj_dir / f"{src.stem}_textures"
        if tex_dir_guess.exists() and tex_dir_guess.is_dir():
            dst_tex_dir = out_dir / tex_dir_guess.name
            copy_dir(tex_dir_guess, dst_tex_dir)

        # B) Best-effort: parse OBJ/MTL to copy mtls + referenced textures
        mtl_files = set()
        tex_files = set()

        try:
            for line in src.read_text(errors="ignore").splitlines():
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.lower().startswith("mtllib "):
                    parts = s.split(maxsplit=1)
                    if len(parts) == 2:
                        for tok in parts[1].split():
                            mtl_files.add(tok)
        except Exception as e:
            print(f"[copy_mesh] WARNING: failed reading OBJ '{src}': {e}")

        map_prefixes = (
            "map_kd", "map_ka", "map_ks", "map_ns", "map_d", "map_bump", "bump",
            "disp", "decal", "refl",
            "norm", "map_norm",
        )

        def _extract_mtl_texture_path(line: str) -> Optional[str]:
            parts = line.strip().split()
            if len(parts) < 2:
                return None
            return parts[-1]

        for mtl_rel in sorted(mtl_files):
            mtl_path = Path(mtl_rel)
            mtl_src = mtl_path if mtl_path.is_absolute() else (obj_dir / mtl_path)

            if mtl_src.exists():
                copy_file(mtl_src)

                try:
                    for line in mtl_src.read_text(errors="ignore").splitlines():
                        s = line.strip()
                        if not s or s.startswith("#"):
                            continue
                        low = s.lower()
                        if any(low.startswith(pfx + " ") for pfx in map_prefixes):
                            tex = _extract_mtl_texture_path(s)
                            if tex:
                                tex_files.add(tex)
                except Exception as e:
                    print(f"[copy_mesh] WARNING: failed reading MTL '{mtl_src}': {e}")
            else:
                print(f"[copy_mesh] WARNING: referenced MTL not found: {mtl_src}")

        for tex_rel in sorted(tex_files):
            tex_path = Path(tex_rel)
            tex_src = tex_path if tex_path.is_absolute() else (obj_dir / tex_path)

            if tex_src.exists() and tex_src.is_file():
                copy_file(tex_src)
            else:
                alt = obj_dir / tex_path.name
                if alt.exists() and alt.is_file():
                    copy_file(alt)
                else:
                    print(f"[copy_mesh] WARNING: referenced texture not found: {tex_src}")

        return str(out_dir / src.name)

    print(f"[copy_mesh] WARNING: unsupported mesh extension '{ext}' for {src}")
    return None


def render_one_npz(
    npz_path: Path,
    png_path: Path,
    tex_path: Path,
    dataset_root: Optional[Path],
    ref_root: Path,
    object_id: str,
    copied_ref_for_object: set,
):
    data = np.load(npz_path, allow_pickle=True)

    required = ["vertices", "faces", "joints", "parents"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing keys {missing} in {npz_path} (has {list(data.keys())})")

    vertices = _as_numpy(data["vertices"]).astype(np.float32, copy=False)
    faces = _as_numpy(data["faces"]).astype(np.int64, copy=False)
    joints = _as_numpy(data["joints"]).astype(np.float32, copy=False)
    parents = _as_numpy(data["parents"]).astype(np.int64, copy=False)

    mesh_path_raw = _npz_get_str(data, "mesh_path")
    mesh_path = resolve_mesh_path_simple(mesh_path_raw, dataset_root=dataset_root)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy reference mesh ONLY ONCE per object_id
    if (object_id not in copied_ref_for_object) and (mesh_path is not None):
        _copy_mesh_for_reference(mesh_path=mesh_path, ref_root=ref_root, object_id=object_id)
        copied_ref_for_object.add(object_id)

    # (1) skeleton overlay (always)
    plot_mesh_with_skeleton(
        vertices=vertices,
        faces=faces,
        joints=joints,
        parents=parents,
        save_path=str(png_path),
        title=npz_path.stem,
    )

    # (2) textured mesh only (if mesh_path resolves)
    if mesh_path is not None:
        plot_textured_mesh_only(
            vertices_trimesh_order=vertices,
            mesh_path=str(mesh_path),
            save_path=str(tex_path),
            title=npz_path.stem + " (textured)",
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", type=str, required=True)
    p.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="If set, write PNGs under this directory (preserving relative paths). "
        "Otherwise, write next to NPZ.",
    )
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--suffix", type=str, default="")
    p.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="If NPZ['mesh_path'] is relative, resolve it as dataset_root / mesh_path.",
    )

    args = p.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve()
    if not in_dir.exists() or not in_dir.is_dir():
        raise FileNotFoundError(f"--in_dir is not a directory: {in_dir}")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    dataset_root = Path(args.dataset_root).expanduser().resolve() if args.dataset_root else None

    npz_files = sorted(iter_npz_files(in_dir, args.recursive))
    if not npz_files:
        print(f"[INFO] No .npz files found in: {in_dir} (recursive={args.recursive})")
        return

    copied_ref_for_object = set()

    n_ok = 0
    n_skip = 0
    n_fail = 0

    for npz_path in npz_files:
        if out_dir is None:
            base = npz_path.with_suffix("")  # drop .npz
            png_path = base.parent / (base.name + args.suffix + ".png")
            tex_path = base.parent / (base.name + args.suffix + "_tex.png")
            ref_root = png_path.parent  # when no out_dir, keep reference_mesh next to outputs
        else:
            rel = npz_path.relative_to(in_dir).with_suffix("")  # drop .npz
            png_path = (out_dir / rel).parent / (rel.name + args.suffix + ".png")
            tex_path = (out_dir / rel).parent / (rel.name + args.suffix + "_tex.png")
            ref_root = out_dir  # IMPORTANT: reference_mesh lives at the OUT ROOT

        if png_path.exists() and tex_path.exists() and not args.overwrite:
            n_skip += 1
            continue

        object_id = _object_id_from_stem(npz_path.stem)

        try:
            render_one_npz(
                npz_path=npz_path,
                png_path=png_path,
                tex_path=tex_path,
                dataset_root=dataset_root,
                ref_root=ref_root,
                object_id=object_id,
                copied_ref_for_object=copied_ref_for_object,
            )
            n_ok += 1
        except Exception as e:
            print(f"[FAIL] {npz_path} ({e})")
            n_fail += 1

    print("------------------------------------------------------------")
    print(f"[DONE] total={len(npz_files)} ok={n_ok} skip={n_skip} fail={n_fail}")
    print("------------------------------------------------------------")


if __name__ == "__main__":
    main()
