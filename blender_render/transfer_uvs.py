#!/usr/bin/env python3
"""
Transfer UVs (and optionally the material) from a reference OBJ onto OBJs with the same
vertex and face layout, e.g. from a textured rest-pose mesh onto its posed copies.

    python transfer_uvs.py --src ref.obj --dst posed_*.obj --out-dir out/
"""
import argparse
import glob
import os
from pathlib import Path
from typing import List, Optional


def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.readlines()


def ensure_newline(line):
    return line if line.endswith("\n") else line + "\n"


def count_lines(lines, prefix):
    return sum(1 for l in lines if l.startswith(prefix))


def collect_src_sections(lines):
    vt_lines = [ensure_newline(l) for l in lines if l.startswith("vt ")]
    face_lines = [ensure_newline(l) for l in lines if l.startswith("f ")]
    material_lines = [ensure_newline(l) for l in lines if l.startswith(("mtllib ", "usemtl "))]
    return vt_lines, face_lines, material_lines


def split_target_lines(lines, remove_material):
    """Return the target lines before and after its face block, without vt/f (and material) lines."""
    face_indices = [i for i, l in enumerate(lines) if l.startswith("f ")]
    if not face_indices:
        raise ValueError("target has no face lines")
    last_face = face_indices[-1]
    prefix, suffix = [], []
    for idx, line in enumerate(lines):
        if line.startswith("vt ") or line.startswith("f "):
            continue
        if remove_material and line.startswith(("mtllib ", "usemtl ")):
            continue
        (suffix if idx > last_face else prefix).append(line)
    return prefix, suffix


def insert_material_lines(prefix, material_lines):
    if not material_lines:
        return prefix
    first_v_idx = next((i for i, l in enumerate(prefix) if l.startswith("v ")), len(prefix))
    insert_idx = 0
    while insert_idx < first_v_idx:
        stripped = prefix[insert_idx].strip()
        if stripped and not stripped.startswith("#"):
            break
        insert_idx += 1
    return prefix[:insert_idx] + material_lines + prefix[insert_idx:]


def insert_vt_lines(prefix, vt_lines):
    if not vt_lines:
        return prefix
    last_v_idx = max((i for i, l in enumerate(prefix) if l.startswith("v ")), default=None)
    if last_v_idx is None:
        raise ValueError("target has no vertex lines")
    return prefix[: last_v_idx + 1] + vt_lines + prefix[last_v_idx + 1:]


def transfer_uvs_obj(src_lines, dst_lines, copy_material):
    src_vt, src_faces, src_material = collect_src_sections(src_lines)
    if not src_vt:
        raise ValueError("source has no vt lines")
    if not src_faces:
        raise ValueError("source has no face lines")
    prefix, suffix = split_target_lines(dst_lines, remove_material=copy_material)
    if copy_material:
        prefix = insert_material_lines(prefix, src_material)
    prefix = insert_vt_lines(prefix, src_vt)
    return prefix + src_faces + suffix


def _check_counts(src_lines, dst_lines, dst_path):
    if count_lines(dst_lines, "v ") != count_lines(src_lines, "v "):
        raise ValueError(f"{dst_path} vertex count {count_lines(dst_lines, 'v ')} != {count_lines(src_lines, 'v ')}")
    if count_lines(dst_lines, "f ") != count_lines(src_lines, "f "):
        raise ValueError(f"{dst_path} face count {count_lines(dst_lines, 'f ')} != {count_lines(src_lines, 'f ')}")


def transfer_uvs(src_path, dst_path, out_path=None, no_copy_material=True, force=False):
    """Transfer UVs from src_path onto dst_path and write out_path (defaults to dst_path)."""
    out_path = Path(out_path if out_path is not None else dst_path)
    src_lines, dst_lines = read_lines(src_path), read_lines(dst_path)
    if not force:
        _check_counts(src_lines, dst_lines, dst_path)
    out_lines = transfer_uvs_obj(src_lines, dst_lines, copy_material=not no_copy_material)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)


def transfer_uvs_bulk(src, dst: Optional[List[str]], dst_dir: Optional[str], out_dir: str,
                      pattern: str, no_copy_material=True, force=False):
    targets = dst if dst else (sorted(glob.glob(os.path.join(dst_dir, pattern))) if dst_dir else [])
    if not targets:
        raise SystemExit("No target OBJs found.")
    for target in targets:
        if os.path.abspath(target) == os.path.abspath(src):
            continue
        out_path = os.path.join(out_dir, os.path.basename(target)) if out_dir else target
        transfer_uvs(src, target, out_path=out_path, no_copy_material=no_copy_material, force=force)
        print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Transfer UVs/material from a reference OBJ.")
    parser.add_argument("--src", required=True, help="OBJ with UVs (vt + faces).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dst", nargs="+", help="Target OBJ paths.")
    group.add_argument("--dst-dir", help="Directory containing target OBJs.")
    parser.add_argument("--pattern", default="*.obj", help="Glob pattern for --dst-dir.")
    parser.add_argument("--out-dir", default="", help="Write outputs here instead of in-place.")
    parser.add_argument("--no-copy-material", action="store_true", help="Do not copy mtllib/usemtl lines.")
    parser.add_argument("--force", action="store_true", help="Skip vertex/face count checks.")
    args = parser.parse_args()
    transfer_uvs_bulk(args.src, args.dst, args.dst_dir, args.out_dir, args.pattern,
                      no_copy_material=args.no_copy_material, force=args.force)


if __name__ == "__main__":
    main()
