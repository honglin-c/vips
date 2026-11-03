#!/usr/bin/env python3
"""
npz_pose_folder_to_bvh.py

Convert a *flat folder* of per-pose NPZs (and optional OBJs) into BVH files.

Your folder contains filenames like (examples):
  Zebra___003_00___0000_tpose_mesh.npz
  Zebra___003_00___0000_rep_0_mesh_#0.npz
  Zebra___003_00___0000_rep_1_mesh_#0.npz
  ...
  Zombie___003___0000_tpose_mesh.npz
  Zombie___003___0000_rep_0_mesh_#0.npz
  ...

Each NPZ contains (at least):
  - joints:   (J,3) float
  - parents:  (J,)  int, root has parent < 0 or parent == self
(Other keys like vertices/faces/mesh_path are ignored here.)

Requested outputs (per "object", i.e. per base key like "Zombie___003___0000"):
  out_dir/<base_key>/
    __tpose.bvh     (>=3 frames, default 3; repeated identical pose)
    __motion.bvh    (1 frame per rep NPZ; T = #rep files found)

Rest pose for BVH:
  - Uses tpose joints as "rest_joints" (for offsets / hierarchy).

Rep discovery:
  - Matches: <base_key>_rep_<k>_mesh_#0.npz and sorts by k.

BVH joint names:
  - joint_00, joint_01, ...

Usage
-----
python npz_pose_folder_to_bvh.py \
  --in_dir  /path/to/folder_with_npz \
  --out_dir /path/to/bvh_out

Options
-------
- --tpose_frames N        (default 3)
- --fps FPS               (default 30)
- --euler_order ZXY|XYZ   (default ZXY)
- --root_translation rest|first|absolute (default rest)
- --limit N               process only first N objects (0 = all)
- --dry_run               print planned outputs, do not write
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# -------------------------
# Math helpers
# -------------------------
def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0, -z, y],
                     [z, 0, -x],
                     [-y, x, 0]], dtype=np.float64)


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = normalize(axis.reshape(1, 3))[0]
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x*x*C,     x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s, c + z*z*C],
    ], dtype=np.float64)


def rot_from_a_to_b(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a_n = a / max(np.linalg.norm(a), eps)
    b_n = b / max(np.linalg.norm(b), eps)

    v = np.cross(a_n, b_n)
    c = float(np.dot(a_n, b_n))
    s = float(np.linalg.norm(v))

    if s < 1e-10:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a_n[0]) > 0.9:
            ax = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = normalize(np.cross(a_n, ax), eps=eps).reshape(3)
        return rot_axis_angle(axis, math.pi)

    vx = skew(v / s)
    R = np.eye(3, dtype=np.float64) + vx * s + (vx @ vx) * (1.0 - c)
    return R


def kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R


def rotmat_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    sy = math.sqrt(R[0, 0]*R[0, 0] + R[1, 0]*R[1, 0])
    singular = sy < 1e-8
    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0.0
    return x, y, z


def rotmat_to_euler_zxy(R: np.ndarray) -> Tuple[float, float, float]:
    x = math.asin(max(-1.0, min(1.0, float(R[2, 1]))))
    cx = math.cos(x)
    if abs(cx) > 1e-8:
        z = math.atan2(-float(R[0, 1]), float(R[1, 1]))
        y = math.atan2(-float(R[2, 0]), float(R[2, 2]))
    else:
        z = math.atan2(float(R[1, 0]), float(R[0, 0]))
        y = 0.0
    return z, x, y


def rad2deg(t: float) -> float:
    return t * 180.0 / math.pi


# -------------------------
# Skeleton helpers
# -------------------------
def build_children(parents: np.ndarray) -> List[List[int]]:
    J = int(parents.shape[0])
    children = [[] for _ in range(J)]
    for j in range(J):
        p = int(parents[j])
        if p == j or p < 0:
            continue
        children[p].append(j)
    return children


def find_root(parents: np.ndarray) -> int:
    for i, p in enumerate(parents.tolist()):
        if p == i or p < 0:
            return i
    return 0


def topo_order(root: int, children: List[List[int]]) -> List[int]:
    order: List[int] = []
    stack = [root]
    while stack:
        j = stack.pop()
        order.append(j)
        for c in reversed(children[j]):
            stack.append(c)
    return order


# -------------------------
# Rotation inference
# -------------------------
def infer_global_rotations(
    rest_joints: np.ndarray,
    def_joints: np.ndarray,
    parents: np.ndarray,
    children: List[List[int]],
    eps: float = 1e-8,
) -> np.ndarray:
    J = rest_joints.shape[0]
    root = find_root(parents)
    order = topo_order(root, children)

    Rg = np.zeros((J, 3, 3), dtype=np.float64)
    for j in order:
        ch = children[j]
        if len(ch) == 0:
            p = int(parents[j])
            if p == j or p < 0:
                Rg[j] = np.eye(3, dtype=np.float64)
            else:
                Rg[j] = Rg[p]
            continue

        A = []
        B = []
        pj_rest = rest_joints[j]
        pj_def = def_joints[j]
        for c in ch:
            a = rest_joints[c] - pj_rest
            b = def_joints[c] - pj_def
            if np.linalg.norm(a) < 1e-10 or np.linalg.norm(b) < 1e-10:
                continue
            A.append(a)
            B.append(b)

        if len(A) == 0:
            p = int(parents[j])
            if p == j or p < 0:
                Rg[j] = np.eye(3, dtype=np.float64)
            else:
                Rg[j] = Rg[p]
            continue

        A = np.stack(A, axis=0)
        B = np.stack(B, axis=0)

        if A.shape[0] == 1:
            R = rot_from_a_to_b(A[0], B[0], eps=eps)
        else:
            A_n = normalize(A, eps=eps)
            B_n = normalize(B, eps=eps)
            R = kabsch(A_n, B_n)
        Rg[j] = R

    return Rg


def global_to_local_rotations(Rg: np.ndarray, parents: np.ndarray) -> np.ndarray:
    J = Rg.shape[0]
    Rl = np.zeros_like(Rg)
    root = find_root(parents)
    for j in range(J):
        p = int(parents[j])
        if j == root or p == j or p < 0:
            Rl[j] = Rg[j]
        else:
            Rl[j] = (Rg[p].T) @ Rg[j]
    return Rl


def rotations_to_eulers_deg(Rl: np.ndarray, euler_order: str) -> np.ndarray:
    J = Rl.shape[0]
    out = np.zeros((J, 3), dtype=np.float64)
    euler_order = euler_order.upper()
    for j in range(J):
        R = Rl[j]
        if euler_order == "ZXY":
            z, x, y = rotmat_to_euler_zxy(R)
            out[j] = [rad2deg(z), rad2deg(x), rad2deg(y)]
        elif euler_order == "XYZ":
            x, y, z = rotmat_to_euler_xyz(R)
            out[j] = [rad2deg(x), rad2deg(y), rad2deg(z)]
        else:
            raise ValueError(f"Unsupported euler_order: {euler_order}")
    return out


# -------------------------
# BVH writer
# -------------------------
def write_bvh(
    out_path: Path,
    rest_joints: np.ndarray,
    parents: np.ndarray,
    motion_root_xyz: np.ndarray,      # (T,3)
    motion_eulers_deg: np.ndarray,    # (T,J,3)
    fps: float,
    euler_order: str,
):
    rest_joints = np.asarray(rest_joints, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    T, J, _ = motion_eulers_deg.shape

    children = build_children(parents)
    root = find_root(parents)

    def offset_of(j: int) -> np.ndarray:
        p = int(parents[j])
        if p == j or p < 0:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)
        return rest_joints[j] - rest_joints[p]

    if euler_order.upper() == "ZXY":
        rot_channels = ["Zrotation", "Xrotation", "Yrotation"]
    elif euler_order.upper() == "XYZ":
        rot_channels = ["Xrotation", "Yrotation", "Zrotation"]
    else:
        raise ValueError(f"Unsupported euler_order: {euler_order}")

    joint_names = [f"joint_{i:02d}" for i in range(J)]

    lines: List[str] = []
    lines.append("HIERARCHY")

    def write_joint(j: int, indent: int, is_root: bool):
        name = joint_names[j]
        ind = "  " * indent
        if is_root:
            lines.append(f"{ind}ROOT {name}")
        else:
            lines.append(f"{ind}JOINT {name}")
        lines.append(f"{ind}{{")
        off = offset_of(j)
        lines.append(f"{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        if is_root:
            ch = ["Xposition", "Yposition", "Zposition"] + rot_channels
            lines.append(f"{ind}  CHANNELS {len(ch)} " + " ".join(ch))
        else:
            lines.append(f"{ind}  CHANNELS 3 " + " ".join(rot_channels))

        if len(children[j]) == 0:
            lines.append(f"{ind}  End Site")
            lines.append(f"{ind}  {{")
            lines.append(f"{ind}    OFFSET 0.000000 0.000000 0.000000")
            lines.append(f"{ind}  }}")
        else:
            for c in children[j]:
                write_joint(c, indent + 1, is_root=False)
        lines.append(f"{ind}}}")

    write_joint(root, indent=0, is_root=True)

    lines.append("MOTION")
    lines.append(f"Frames: {T}")
    lines.append(f"Frame Time: {1.0/float(fps):.6f}")

    order = topo_order(root, children)

    for t in range(T):
        row_vals: List[float] = []
        rx, ry, rz = motion_root_xyz[t].tolist()
        row_vals.extend([rx, ry, rz])
        for j in order:
            r0, r1, r2 = motion_eulers_deg[t, j].tolist()
            row_vals.extend([r0, r1, r2])
        lines.append(" ".join(f"{v:.6f}" for v in row_vals))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


# -------------------------
# Folder discovery
# -------------------------
TP_RE = re.compile(r"^(?P<base>.+?)_tpose_mesh\.npz$")
REP_RE = re.compile(r"^(?P<base>.+?)_rep_(?P<rep>\d+)_mesh_#0\.npz$")


@dataclass
class ObjectGroup:
    base: str
    tpose_npz: Optional[Path]
    rep_npzs: List[Tuple[int, Path]]  # (rep_idx, path)


def group_npzs(in_dir: Path) -> List[ObjectGroup]:
    tpose_map: Dict[str, Path] = {}
    reps_map: Dict[str, List[Tuple[int, Path]]] = {}

    for p in sorted(in_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() != ".npz":
            continue

        m = TP_RE.match(p.name)
        if m:
            base = m.group("base")
            tpose_map[base] = p
            continue

        m = REP_RE.match(p.name)
        if m:
            base = m.group("base")
            rep_idx = int(m.group("rep"))
            reps_map.setdefault(base, []).append((rep_idx, p))
            continue

    bases = sorted(set(tpose_map.keys()) | set(reps_map.keys()))
    out: List[ObjectGroup] = []
    for base in bases:
        reps = sorted(reps_map.get(base, []), key=lambda x: x[0])
        out.append(ObjectGroup(base=base, tpose_npz=tpose_map.get(base), rep_npzs=reps))
    return out


def load_joints_parents(npz_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    z = np.load(str(npz_path), allow_pickle=True)
    if "joints" not in z or "parents" not in z:
        raise KeyError(f"Missing joints/parents in {npz_path} (keys={list(z.keys())})")
    joints = np.asarray(z["joints"], dtype=np.float64)
    parents = np.asarray(z["parents"], dtype=np.int64)

    if joints.ndim != 2 or joints.shape[1] != 3:
        raise ValueError(f"Bad joints shape {joints.shape} in {npz_path}")
    if parents.ndim != 1 or parents.shape[0] != joints.shape[0]:
        raise ValueError(f"Bad parents shape {parents.shape} for joints {joints.shape} in {npz_path}")
    return joints, parents


def out_paths_for_base(out_dir: Path, base: str) -> Tuple[Path, Path]:
    # NEW requested layout:
    # out_dir/<base_key>/__tpose.bvh and __motion.bvh
    base_dir = out_dir / base
    tpose_bvh = base_dir / "__tpose.bvh"
    motion_bvh = base_dir / "__motion.bvh"
    return tpose_bvh, motion_bvh


def build_motion_from_defs(
    rest_joints: np.ndarray,
    parents: np.ndarray,
    def_joints_all: np.ndarray,   # (T,J,3)
    euler_order: str,
    root_translation: str,
) -> Tuple[np.ndarray, np.ndarray]:
    rest_joints = np.asarray(rest_joints, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    def_joints_all = np.asarray(def_joints_all, dtype=np.float64)

    if def_joints_all.ndim != 3 or def_joints_all.shape[-1] != 3:
        raise ValueError(f"def_joints_all must be (T,J,3), got {def_joints_all.shape}")
    T, J, _ = def_joints_all.shape
    if rest_joints.shape != (J, 3):
        raise ValueError(f"rest_joints {rest_joints.shape} != (J,3) with J={J}")

    children = build_children(parents)
    root = find_root(parents)

    def_root = def_joints_all[:, root, :]
    if root_translation == "rest":
        motion_root_xyz = def_root - rest_joints[root][None, :]
    elif root_translation == "first":
        motion_root_xyz = def_root - def_root[0:1, :]
    elif root_translation == "absolute":
        motion_root_xyz = def_root
    else:
        raise ValueError(f"Unknown root_translation: {root_translation}")

    motion_eulers_deg = np.zeros((T, J, 3), dtype=np.float64)
    for t in range(T):
        def_j = def_joints_all[t]
        Rg = infer_global_rotations(rest_joints, def_j, parents, children)
        Rl = global_to_local_rotations(Rg, parents)
        motion_eulers_deg[t] = rotations_to_eulers_deg(Rl, euler_order)

    return motion_root_xyz, motion_eulers_deg


def convert_group(
    g: ObjectGroup,
    out_dir: Path,
    fps: float,
    euler_order: str,
    root_translation: str,
    tpose_frames: int,
    allow_no_tpose: bool,
    dry_run: bool,
) -> Tuple[bool, str]:
    tpose_path, motion_path = out_paths_for_base(out_dir, g.base)

    if g.tpose_npz is None:
        if not allow_no_tpose:
            return False, f"[SKIP] {g.base}: missing tpose npz"
        if len(g.rep_npzs) == 0:
            return False, f"[SKIP] {g.base}: no tpose and no reps"
        rest_joints, parents = load_joints_parents(g.rep_npzs[0][1])
    else:
        rest_joints, parents = load_joints_parents(g.tpose_npz)

    # --- tpose BVH (repeat same pose N frames) ---
    Tt = max(1, int(tpose_frames))
    def_joints_tpose = np.repeat(rest_joints[None, :, :], repeats=Tt, axis=0)
    root_xyz_t, eulers_t = build_motion_from_defs(
        rest_joints=rest_joints,
        parents=parents,
        def_joints_all=def_joints_tpose,
        euler_order=euler_order,
        root_translation=root_translation,
    )

    # --- motion BVH (each rep is one frame) ---
    if len(g.rep_npzs) == 0:
        if dry_run:
            return True, f"[DRY] would write {tpose_path} ; [SKIP motion: no reps]"
        write_bvh(
            out_path=tpose_path,
            rest_joints=rest_joints,
            parents=parents,
            motion_root_xyz=root_xyz_t,
            motion_eulers_deg=eulers_t,
            fps=fps,
            euler_order=euler_order,
        )
        return True, f"Wrote {tpose_path} ; [SKIP motion: no reps]"

    def_list = []
    for rep_idx, rep_path in g.rep_npzs:
        joints_i, parents_i = load_joints_parents(rep_path)
        if parents_i.shape != parents.shape or np.any(parents_i != parents):
            return False, f"[FAIL] {g.base}: parents mismatch in {rep_path.name}"
        if joints_i.shape != rest_joints.shape:
            return False, f"[FAIL] {g.base}: joints shape {joints_i.shape} != rest {rest_joints.shape} in {rep_path.name}"
        def_list.append(joints_i)

    def_joints_motion = np.stack(def_list, axis=0)  # (T,J,3)
    root_xyz_m, eulers_m = build_motion_from_defs(
        rest_joints=rest_joints,
        parents=parents,
        def_joints_all=def_joints_motion,
        euler_order=euler_order,
        root_translation=root_translation,
    )

    if dry_run:
        return True, f"[DRY] would write {tpose_path} (tpose {Tt}f) and {motion_path} (motion {len(def_list)}f)"

    write_bvh(
        out_path=tpose_path,
        rest_joints=rest_joints,
        parents=parents,
        motion_root_xyz=root_xyz_t,
        motion_eulers_deg=eulers_t,
        fps=fps,
        euler_order=euler_order,
    )
    write_bvh(
        out_path=motion_path,
        rest_joints=rest_joints,
        parents=parents,
        motion_root_xyz=root_xyz_m,
        motion_eulers_deg=eulers_m,
        fps=fps,
        euler_order=euler_order,
    )
    return True, f"Wrote {tpose_path} (tpose {Tt}f) and {motion_path} (motion {len(def_list)}f)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True, help="Folder containing *_tpose_mesh.npz and *_rep_*_mesh_#0.npz")
    ap.add_argument("--out_dir", type=str, required=True, help="Where to write BVHs")
    ap.add_argument("--tpose_frames", type=int, default=3, help="Number of frames for the tpose BVH (repeat same pose)")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--euler_order", type=str, default="ZXY", choices=["ZXY", "XYZ"])
    ap.add_argument("--root_translation", type=str, default="rest", choices=["rest", "first", "absolute"])
    ap.add_argument("--limit", type=int, default=0, help="Process only first N objects (0 = all)")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--allow_no_tpose", action="store_true", help="If set, will use first rep as rest pose when tpose is missing")

    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)

    if not in_dir.is_dir():
        raise FileNotFoundError(f"in_dir not found: {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = group_npzs(in_dir)
    if args.limit and args.limit > 0:
        groups = groups[:args.limit]

    print(f"[INFO] in_dir:   {in_dir}")
    print(f"[INFO] out_dir:  {out_dir}")
    print(f"[INFO] objects:  {len(groups)}")
    print(f"[INFO] tpose_frames={args.tpose_frames} fps={args.fps} euler_order={args.euler_order} root_translation={args.root_translation}")

    n_ok, n_fail, n_skip = 0, 0, 0
    for i, g in enumerate(groups, start=1):
        ok, msg = convert_group(
            g=g,
            out_dir=out_dir,
            fps=args.fps,
            euler_order=args.euler_order,
            root_translation=args.root_translation,
            tpose_frames=args.tpose_frames,
            allow_no_tpose=args.allow_no_tpose,
            dry_run=args.dry_run,
        )
        tag = "OK" if ok else "FAIL"
        if msg.startswith("[SKIP]"):
            n_skip += 1
            tag = "SKIP"
        elif ok:
            n_ok += 1
        else:
            n_fail += 1
        print(f"[{i:06d}/{len(groups):06d}] [{tag}] {msg}")

    print(f"[DONE] ok={n_ok} skip={n_skip} fail={n_fail} total={len(groups)}")


if __name__ == "__main__":
    main()