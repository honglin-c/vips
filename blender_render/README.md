# Rendering ViPS samples with Blender

The figures in the paper were rendered with Blender. This folder renders every pose sampled by `sample.generate` as a textured mesh with the skeleton overlaid, from two viewpoints, and can also export the posed, textured meshes as GLBs.

## Requirements

* [Blender](https://www.blender.org/download/) 4.x (tested with 4.1 and 4.5). Make sure it is on your `PATH`, or point to the executable with `--blender` or the `BLENDER` environment variable.
* The conda environment of this repository (`trimesh`, `numpy`, `tqdm`). No extra Python packages are needed; the Blender side uses only `bpy`.

## Inputs

The scripts take the output directory of `sample.generate` as is. For every sample they look for

```
<key>_rep_<r>_#0.obj          posed mesh
<key>_rep_<r>_mesh_#0.npz     matching skeleton (joints, parents)
<key>_tpose_mesh.{obj,npz}    rest pose
reference_mesh/<key>/0000.glb textured reference mesh
```

where `<key>` is the object key of the character, e.g. `Bear___000_00___0000`. The `reference_mesh/` folder is created by `utils/render_npz_dir_to_png.py`, which `sample.generate` runs after sampling (so do not set `ANYTOP_SKIP_RENDER` if you want textures). The reference mesh has the same vertices as the posed OBJ, so its UVs and texture are transferred by vertex index. Samples without a reference mesh are rendered untextured in grey.

## Rendering

From the repository root:

```shell
python blender_render/render_samples.py \
  --input_dir save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/0_samples000500000_test \
  --output_dir renders/0_samples000500000_test
```

This writes `<key>_rep_<r>.png` and `<key>_rep_<r>_view2.png` (and `<key>_tpose.png` for the rest pose) into `--output_dir`, which defaults to `<input_dir>/blender_renders`. `--input_dir` is searched recursively, so a folder holding several sampling runs can be rendered in one go.

| Flag | Description |
| --- | --- |
| `--blender <path>` | Blender executable (default: `$BLENDER`, then `blender` on `PATH`) |
| `--no_skel` | Render the mesh only, without the skeleton |
| `--joint_radius`, `--bone_radius` | Size of the skeleton spheres (default 0.01) and cylinders (default 0.005) |
| `--skip_existing` | Skip samples whose PNGs already exist |
| `--flat_output` | Write all PNGs directly into `--output_dir`, encoding sub-folders in the file names |
| `--num_workers N --worker_idx i` | Render every N-th sample, to run several processes in parallel |
| `--single_refmesh` | Use the single sub-folder of `reference_mesh/` for every sample, whatever its name |
| `--quiet` | Suppress per-sample output |

## Exporting GLBs

To export the posed, textured meshes as GLBs, e.g. for a web viewer:

```shell
python blender_render/convert_samples_to_glb.py --input_dir <output_dir of sample.generate> --output_dir <glb_dir>
```

UVs, normals and the material are taken from the reference mesh by face correspondence.

## How it works

| File | Role |
| --- | --- |
| `render_samples.py` | Entry point: finds the samples and runs the three steps below for each |
| `sample_io.py` | Discovers samples and transfers the UVs and texture of the reference mesh onto the posed OBJ |
| `meshify_skeleton.py` | Turns the joints and parents of the NPZ into a GLB of spheres (joints) and cylinders (bones) |
| `blender_render_script.py` | Runs inside Blender: imports the OBJ and the skeleton GLB, fits the camera to the content and renders the two views |
| `vips_viewer_overlay.blend` | Blender scene with camera, light, world, the `ViPS_surface` material for untextured meshes, and a compositor that overlays the skeleton view layer on the body view layer |
| `transfer_uvs.py` | Standalone helper to copy UVs from one OBJ onto others with the same topology |
| `convert_samples_to_glb.py` | GLB export described above |

`blender_render_script.py` can also be run on a single mesh by hand:

```shell
blender --background blender_render/vips_viewer_overlay.blend --python blender_render/blender_render_script.py -- \
  --obj mesh.obj --skeleton skeleton.glb --out view1.png --out2 view2.png --textured
```
