#!/usr/bin/env python3
"""
Export the sampled poses as textured GLBs (UVs, normals and material taken from the
reference mesh), e.g. for viewing in a browser or importing into other tools.

    python blender_render/convert_samples_to_glb.py --input_dir <output_dir of sample.generate> --output_dir glbs/
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from sample_io import read_samples, write_sample_glb


def convert_samples_to_glb(input_dir: Path, output_dir: Path, flat_output: bool = False,
                           single_refmesh: bool = False, glossiness: float = 0.0) -> int:
    samples = [s for s in read_samples(input_dir, single_refmesh=single_refmesh) if s.mesh_path is not None]
    n_missing_ref = sum(1 for s in samples if s.ref_mesh_path is None)
    if n_missing_ref:
        print(f"WARNING: {n_missing_ref} samples have no reference mesh and are skipped.")

    n_errors = 0
    for sample in tqdm(samples):
        if sample.ref_mesh_path is None:
            continue
        rel = Path(".") if flat_output else sample.mesh_path.parent.relative_to(input_dir)
        output_path = output_dir / rel / f"{sample.name}.glb"
        try:
            write_sample_glb(sample, output_path, override_glossiness=glossiness)
        except Exception as e:
            print(f"  [ERROR] {sample.name}: {e}")
            n_errors += 1
    return n_errors


def main():
    parser = argparse.ArgumentParser(description="Export sampled poses as textured GLBs.")
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="Directory with the OBJ samples and a reference_mesh/ folder (searched recursively).")
    parser.add_argument("--output_dir", type=Path, required=True, help="Where to write the GLBs.")
    parser.add_argument("--flat_output", action="store_true", help="Ignore subfolders of input_dir in the output.")
    parser.add_argument("--single_refmesh", action="store_true",
                        help="reference_mesh/ holds a single subfolder that is used for every sample.")
    parser.add_argument("--glossiness", type=float, default=0.0, help="Glossiness written into the GLB material.")
    args = parser.parse_args()

    n_errors = convert_samples_to_glb(
        args.input_dir.expanduser().resolve(), args.output_dir.expanduser().resolve(),
        flat_output=args.flat_output, single_refmesh=args.single_refmesh, glossiness=args.glossiness,
    )
    sys.exit(1 if n_errors else 0)


if __name__ == "__main__":
    main()
