#!/usr/bin/env python3
"""
Render the poses sampled by ``sample.generate`` with Blender: textured mesh with the
skeleton overlaid, two views per sample.

    python blender_render/render_samples.py --input_dir <output_dir of sample.generate>

For every sample found in --input_dir (see sample_io.py for the expected files):
  1. the skeleton NPZ is turned into a GLB of spheres and cylinders (meshify_skeleton.py)
  2. UVs and texture of the reference mesh are transferred onto the posed OBJ (sample_io.py)
  3. Blender renders both from vips_viewer_overlay.blend (blender_render_script.py)
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from meshify_skeleton import meshify_skeleton
from sample_io import Sample, read_samples, write_sample_obj

SCRIPT_DIR = Path(__file__).parent.resolve()
BLEND_FILE = SCRIPT_DIR / "vips_viewer_overlay.blend"
BLENDER_RENDER_SCRIPT_FILE = SCRIPT_DIR / "blender_render_script.py"

BLENDER_CANDIDATES = [
    "/usr/local/bin/blender",
    "/usr/bin/blender",
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "C:/Program Files/Blender Foundation/Blender 4.1/blender.exe",
]


def find_blender(blender_bin: Optional[str] = None) -> Path:
    """Resolve the Blender executable: --blender, then $BLENDER, then PATH, then common locations."""
    candidates = [blender_bin, os.environ.get("BLENDER"), shutil.which("blender")] + BLENDER_CANDIDATES
    for c in candidates:
        if c and Path(c).expanduser().is_file():
            return Path(c).expanduser().resolve()
    raise FileNotFoundError(
        "Blender not found. Pass --blender <path to executable> or set the BLENDER environment variable."
    )


def render_with_blender(
    obj_path: Optional[Path],
    skeleton_glb: Optional[Path],
    output_png: Path,
    output_png_view2: Path,
    has_texture: bool,
    blender_bin: Path,
) -> None:
    """Launch Blender headlessly to render the mesh + skeleton overlay (two views)."""
    cmd = [
        str(blender_bin), "--background", str(BLEND_FILE),
        "--python", str(BLENDER_RENDER_SCRIPT_FILE), "--",
        "--out", str(output_png), "--out2", str(output_png_view2),
    ]
    if obj_path is not None:
        cmd += ["--obj", str(obj_path)]
    if skeleton_glb is not None:
        cmd += ["--skeleton", str(skeleton_glb)]
    if has_texture:
        cmd += ["--textured"]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not output_png.exists():
        raise RuntimeError(
            f"Blender render failed (exit code {result.returncode}):\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
        )


def render_sample(
    sample: Sample,
    output_png: Path,
    output_png_view2: Path,
    blender_bin: Path,
    verbose: bool = True,
    joint_radius: float = 0.01,
    bone_radius: float = 0.005,
    no_skel: bool = False,
) -> None:
    """Full pipeline for a single sample."""
    if verbose:
        print(f"  Mesh:      {sample.mesh_path.name if sample.mesh_path else '(none)'}")
        print(f"  Skeleton:  {sample.skeleton_path.name if sample.skeleton_path else '(none)'}")
        print(f"  Reference: {sample.ref_mesh_path if sample.ref_mesh_path else '(none, untextured)'}")
        print(f"  Output:    {output_png}, {output_png_view2}")

    output_png.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vips_render_") as tmp_dir:
        tmp = Path(tmp_dir)

        skeleton_glb = None
        if not no_skel and sample.skeleton_path is not None:
            if verbose:
                print("  [1/3] Building skeleton GLB...")
            skeleton_glb = meshify_skeleton(
                sample.skeleton_path, tmp / f"{sample.name}_skeleton.glb",
                joint_radius=joint_radius, bone_radius=bone_radius,
            )

        obj_path, has_texture = None, False
        if sample.mesh_path is not None:
            if verbose:
                print("  [2/3] Transferring UVs and texture...")
            obj_path = tmp / sample.mesh_path.name
            has_texture = write_sample_obj(sample, obj_path)

        if verbose:
            print("  [3/3] Rendering with Blender...")
        render_with_blender(obj_path, skeleton_glb, output_png, output_png_view2, has_texture, blender_bin)

    if verbose:
        print(f"  Done -> {output_png.name}, {output_png_view2.name}")


def output_paths(sample: Sample, input_dir: Path, output_dir: Path, flat_output: bool):
    sample_dir = (sample.mesh_path or sample.skeleton_path).parent
    rel = sample_dir.relative_to(input_dir)
    if flat_output:
        prefix = "" if rel == Path(".") else str(rel).replace(os.sep, "--") + "--"
        return output_dir / f"{prefix}{sample.name}.png", output_dir / f"{prefix}{sample.name}_view2.png"
    return output_dir / rel / f"{sample.name}.png", output_dir / rel / f"{sample.name}_view2.png"


def main():
    parser = argparse.ArgumentParser(description="Render sampled poses with Blender (mesh + skeleton overlay).")
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="Directory with the OBJ/NPZ samples and a reference_mesh/ folder, "
                             "as written by sample.generate. Searched recursively.")
    parser.add_argument("--output_dir", type=Path, default=None,
                        help="Where to write the PNGs (default: <input_dir>/blender_renders).")
    parser.add_argument("--blender", type=str, default=None,
                        help="Blender executable (default: $BLENDER, then 'blender' on PATH).")
    parser.add_argument("--flat_output", action="store_true",
                        help="Write all PNGs directly into output_dir, encoding subfolders in the file name.")
    parser.add_argument("--single_refmesh", action="store_true",
                        help="reference_mesh/ holds a single subfolder that is used for every sample, "
                             "whatever its name.")
    parser.add_argument("--no_skel", action="store_true", help="Render the mesh only, without the skeleton.")
    parser.add_argument("--skip_existing", action="store_true", help="Skip samples whose PNGs already exist.")
    parser.add_argument("--joint_radius", type=float, default=0.01, help="Radius of the joint spheres.")
    parser.add_argument("--bone_radius", type=float, default=0.005, help="Radius of the bone cylinders.")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Split the samples between this many processes (launch one per --worker_idx).")
    parser.add_argument("--worker_idx", type=int, default=0, help="Index of this worker, 0-based.")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress per-sample output.")
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}")
        sys.exit(1)
    output_dir = (args.output_dir or input_dir / "blender_renders").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    blender_bin = find_blender(args.blender)
    print(f"Using Blender: {blender_bin}")
    print(f"Blend file:    {BLEND_FILE}")
    print(f"Input dir:     {input_dir}")
    print(f"Output dir:    {output_dir}")

    samples = read_samples(input_dir, single_refmesh=args.single_refmesh, verbose=not args.quiet)
    samples = [s for s in samples if s.mesh_path is not None or (s.skeleton_path is not None and not args.no_skel)]
    jobs = [(s, *output_paths(s, input_dir, output_dir, args.flat_output)) for s in samples]

    if args.skip_existing:
        n_before = len(jobs)
        jobs = [j for j in jobs if not (j[1].exists() and j[2].exists())]
        print(f"Skipping {n_before - len(jobs)} existing renders.")
    if args.num_workers > 1:
        jobs = jobs[args.worker_idx::args.num_workers]

    n_missing_ref = sum(1 for s, _, _ in jobs if s.ref_mesh_path is None)
    n_missing_skel = sum(1 for s, _, _ in jobs if s.skeleton_path is None)
    if n_missing_ref and not args.quiet:
        print(f"WARNING: {n_missing_ref} samples have no reference mesh and are rendered untextured.")
    if n_missing_skel and not args.no_skel:
        print(f"WARNING: {n_missing_skel} samples have no skeleton NPZ and are rendered without skeleton.")
    print(f"Worker {args.worker_idx}/{args.num_workers}: rendering {len(jobs)} samples")

    errors: List[str] = []
    for sample, png, png_view2 in tqdm(jobs):
        try:
            render_sample(
                sample, png, png_view2, blender_bin, verbose=not args.quiet,
                joint_radius=args.joint_radius, bone_radius=args.bone_radius, no_skel=args.no_skel,
            )
        except Exception as e:  # keep going, report at the end
            msg = f"  [ERROR] {sample.name}: {e}"
            print(msg)
            errors.append(msg)

    print(f"\nProcessed {len(jobs)} samples.")
    if errors:
        print(f"{len(errors)} errors:")
        for e in errors:
            print(e)
        sys.exit(1)
    print("All done.")


if __name__ == "__main__":
    main()
