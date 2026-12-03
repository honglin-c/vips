# ViPS: Video-informed Pose Spaces for Auto-Rigged Meshes

[Honglin Chen](https://www.cs.columbia.edu/~honglinchen/), [Karran Pandey](https://karranpandey.github.io/), [Rundi Wu](https://www.cs.columbia.edu/~rundi/), [Matheus Gadelha](http://mgadelha.me/), [Yannick Hold-Geoffroy](https://yannickhold.com/), [Ayush Tewari](https://ayushtewari.com/), [Niloy J. Mitra](http://www0.cs.ucl.ac.uk/people/N.Mitra.html), [Changxi Zheng](http://www.cs.columbia.edu/~cxz/), [Paul Guerrero](https://paulguerrero.net/)

*ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2026)*

[**Project page**](https://honglin-c.github.io/vips/) | [**arXiv**](https://arxiv.org/abs/2604.17623) | [**Checkpoint & processed data**](https://huggingface.co/chl9797/vips) | [**Raw dataset**](https://huggingface.co/datasets/chl9797/vips-4d-motion) | [**Data viewer**](https://www.cs.columbia.edu/cg/vips-data/) | [**Data-generation code (coming soon)**](https://github.com/honglin-c/vips-datagen)

![teaser](https://honglin-c.github.io/vips/assets/vips_teaser_v2.png)

ViPS is a feed-forward model that lifts a static auto-rigged mesh into a plausible, editable pose space by distilling motion priors from a pretrained video diffusion model. Given a mesh with a skeleton and skinning weights, ViPS samples diverse, plausible poses for it in about half a second per pose, including for species and characters never seen during training.

**This repository contains the pose diffusion model: inference, training and dataset preprocessing.** The data-generation pipeline will be released separately in [vips-datagen](https://github.com/honglin-c/vips-datagen) (coming soon).

<details>
<summary>How the model and its training data are built</summary>

The model is a diffusion model over joint poses, conditioned on the mesh geometry and the skeleton. Its training data is built by animating rigged meshes with an image-to-video model, reconstructing the per-frame meshes and optimising the pose of the rig to match every frame.

</details>

**Contents:** [Installation](#installation) · [Download](#download-the-checkpoint-and-test-sets) · [Inference](#inference) · [Rendering with Blender](#rendering-with-blender) · [Training](#training) · [Using your own data](#using-your-own-data) · [Limitations](#limitations) · [Citation](#citation)

## Installation

Tested on Ubuntu 22.04 with a single NVIDIA GPU. You need conda (or miniconda); the environment installs Python 3.8 and PyTorch 2.4 with CUDA 12.1.

```shell
git clone https://github.com/honglin-c/vips.git
cd vips
conda env create -f environment.yaml
conda activate vips
pip install git+https://github.com/inbar-2344/Motion.git   # BVH utilities, not on PyPI
```

## Download the checkpoint and test sets

The checkpoint and the two processed test sets (about 5.4 GB) are on [Hugging Face](https://huggingface.co/chl9797/vips). From the repository root:

```shell
pip install -U huggingface_hub   # provides the `hf` command
hf download chl9797/vips --local-dir . --include "save/*"
hf download chl9797/vips --local-dir . --include "dataset/test_*.zip"
unzip -q dataset/test_seen_species.zip -d dataset
unzip -q dataset/test_unseen_species.zip -d dataset
```

Neither test set contains characters used in training: `test_seen_species` holds new individuals of species seen during training, and `test_unseen_species` holds species never seen during training.

<details>
<summary>Resulting folder layout and test-set details</summary>

```
save/
  all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/
    args.json           # model and diffusion hyper-parameters, must sit next to the checkpoint
    model000500000.pt   # released checkpoint (9.8 MB)
dataset/
  test_seen_species/    # new individuals of species SEEN during training (238 characters, 72 species)
    cond.npy            # skeleton, mesh, skinning weights and features of every character
    metadata.txt
    glbs/               # textured reference meshes, used only for rendering
  test_unseen_species/  # individuals of species UNSEEN during training (132 characters, 42 species)
    cond.npy
    metadata.txt
    glbs/
```

Use `test_seen_species` to evaluate generalisation to new individuals of known species, and `test_unseen_species` to evaluate generalisation to new species. The raw data behind both sets (the reference image, SAM 3D mesh and RigAnything rig of every character) is in the [ViPS dataset](https://huggingface.co/datasets/chl9797/vips-4d-motion). It is not needed for inference.

</details>

## Inference

Every character is identified by an object key of the form `<Species>___<individual>___<frame>`, e.g. `Mink___001_00___0000`; the keys of a set are the keys of its `cond.npy`. To sample 10 poses for each of two characters of species never seen during training:

```shell
python -m sample.generate \
  --model_path save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/model000500000.pt \
  --cond_path dataset/test_unseen_species/cond.npy \
  --object_type Batman___003___0000 Mink___001_00___0000 \
  --num_repetitions 10 \
  --output_dir outputs/test_unseen_species
```

This writes the posed meshes (`.obj`) and quick preview renders (`.png`) to `outputs/test_unseen_species/`.

For new individuals of species seen during training, sample from the other test set:

```shell
python -m sample.generate \
  --model_path save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/model000500000.pt \
  --cond_path dataset/test_seen_species/cond.npy \
  --object_type Owl___003___0000 Werewolf___000___0000 \
  --num_repetitions 10 \
  --output_dir outputs/test_seen_species
```

To sample 10 random characters instead of naming them, replace `--object_type` with `--object_num 10`.

<details>
<summary>All sampling options</summary>

| Option | Description |
| --- | --- |
| `--model_path` | Checkpoint. `args.json` is read from the same folder. |
| `--cond_path` | `cond.npy` of the set the characters come from. It must match the keys passed to `--object_type`. |
| `--object_type` | One or more object keys. All requested characters are sampled in one batch, so the poses depend on which characters are requested and in which order. |
| `--object_num` | Number of random characters to sample, used when `--object_type` is not given. |
| `--num_repetitions` | Number of poses to sample per character. |
| `--output_dir` | Output folder. If empty, a `samples_*` folder is created next to the checkpoint. |
| `--seed`, `--device` | Random seed (default 10) and GPU index. |

</details>

<details>
<summary>Output files and preview rendering</summary>

For each character `<key>` and repetition `<r>`, `--output_dir` contains:

| File | Content |
| --- | --- |
| `<key>_rep_<r>_#0.obj` | Mesh deformed to the sampled pose with linear blend skinning |
| `<key>_rep_<r>_mesh_#0.npz` | Posed vertices, faces, joint positions, parents and the reference mesh path |
| `<key>_tpose_mesh.{obj,npz}` | Rest pose, written once per character |
| `reference_mesh/<key>/` | Copy of the textured reference mesh, written by the preview renderer and used by the [Blender renderer](#rendering-with-blender) |
| `<key>_rep_<r>_mesh_#0.png` | Quick preview: posed mesh with the skeleton overlaid |
| `<key>_rep_<r>_mesh_#0_tex.png` | Quick preview: posed textured mesh, using the reference mesh from `glbs/` |

The previews are rendered by `utils/render_npz_dir_to_png.py`, which runs automatically after sampling. Set `VIPS_SKIP_RENDER=1` to skip it, and render later with

```shell
python utils/render_npz_dir_to_png.py --in_dir outputs/test_unseen_species --dataset_root dataset/test_unseen_species --overwrite
```

</details>

<details>
<summary>Object keys of the characters shown in the paper</summary>

The characters of the paper's figures are all in the released test sets. Remember to pass the matching `--cond_path`.

Zero-shot gallery (Fig. 9). From `dataset/test_seen_species/cond.npy`:

```
Badger___000_00___0000 Capybara___000_00___0000 Child___000___0000 Dragon___003___0000
Fish___000___0000 Flamingo___003___0000 Goat___002_00___0000 Owl___003___0000
Pteranodon___003___0000 Shark___003___0000 Werewolf___000___0000
```

From `dataset/test_unseen_species/cond.npy`:

```
Troll___002___0000 Iguana___003_00___0000
```

Comparison with the baselines (Fig. 7 and the project page):

```
# dataset/test_seen_species/cond.npy
Eagle___002___0000 Alien___003___0000 Camel___000_00___0000
# dataset/test_unseen_species/cond.npy
Mink___001_00___0000 Batman___003___0000
```

More keys to try:

```
# dataset/test_seen_species/cond.npy
Armadillo___000_00___0000 Bat___001___0000 Giraffe___000_00___0000 Ostrich___001___0000 Pangolin___000_00___0000
# dataset/test_unseen_species/cond.npy
Bear___000_00___0000 Ferret___001_00___0000 Ninja___002___0000 Rabbit___001___0000 Weasel___001_00___0000
```

</details>

## Rendering with Blender

The figures in the paper were rendered with [Blender](https://www.blender.org/download/) 4.x, not with the quick preview renderer. To render every sample in an output folder as a textured mesh with the skeleton overlaid, from two viewpoints:

```shell
python blender_render/render_samples.py --input_dir outputs --output_dir renders
```

Add `--num_workers N --worker_idx i` to render with several processes in parallel. See [blender_render/README.md](blender_render/README.md) for all options and for exporting the posed meshes as textured GLBs.

## Training

Training needs the processed training set, `train_set.zip` (1.3 GB) on [Hugging Face](https://huggingface.co/chl9797/vips), and takes about three days on a single RTX A6000 for 500k iterations.

```shell
hf download chl9797/vips --local-dir . --include "dataset/train_set.zip"
unzip -q dataset/train_set.zip -d dataset
python -m train.train_vips \
  --model_prefix all_100_v3_resample \
  --lambda_simple 1e0 --lambda_reg 1e1 \
  --batch_size 32 --device 0 \
  --save_interval 5000 \
  --gen_during_training --gen_num_repetitions 6 --gen_num_samples 3
```

Checkpoints are written to `save/<model_prefix>_dataset_truebones_bs_<batch_size>_latentdim_<latent_dim>/model<step>.pt`. If a folder with that name already exists, such as the one of the downloaded checkpoint, a suffix `_1`, `_2`, ... is added instead of overwriting it.

<details>
<summary>Training set contents and location</summary>

`dataset/train_set/` holds `cond.npy` (one entry per character), `poses/` (one `.npy` per pose sample) and `metadata.txt`. Training reads the dataset from `DATASET_DIR` in `data_loaders/truebones/truebones_utils/param_utils.py`, which points at `dataset/train_set` by default. Change it to train on your own processed set (see [Building a training set](#building-a-training-set)).

</details>

<details>
<summary>How the released checkpoint was trained</summary>

The released checkpoint was not trained from scratch with the command above. It was resumed from step 260k of an earlier run with the same settings but without pose-magnitude resampling of the training data:

```shell
python -m train.train_vips \
  --model_prefix all_100_v3_resample \
  --lambda_simple 1e0 --lambda_reg 1e1 \
  --batch_size 32 --device 1 \
  --save_interval 5000 \
  --gen_during_training --gen_num_repetitions 6 --gen_num_samples 3 \
  --ml_platform_type WandBPlatform \
  --resume_checkpoint save/all_100_v3_dataset_truebones_bs_32_latentdim_128/model000260000.pt \
  --save_dir save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/
```

</details>

<details>
<summary>Training options</summary>

| Option | Description |
| --- | --- |
| `--lambda_simple`, `--lambda_reg` | Weights of the diffusion denoising loss and the skeleton (bone length) regularisation loss |
| `--gen_during_training` | Samples poses at every saved checkpoint to monitor training visually; slows training down |
| `--resume_checkpoint <model.pt>` | Resumes from a checkpoint; `--overwrite` allows reusing an existing save folder |
| `--balanced` | Samples all characters equally often |
| `--ml_platform_type` | `NoPlatform` (default), `WandBPlatform` or `TensorboardPlatform`. WandB reads `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` (default `vips`) from the environment. |
| `--device` | GPU index |

All options are defined in `utils/parser_util.py`.

</details>

## Using your own data

Our meshes are auto-rigged with [RigAnything](https://github.com/Isabella98Liu/RigAnything), and their semantic features are computed with [Diff3F](https://github.com/niladridutt/Diffusion-3D-Features). The scripts that run rigging and feature extraction on new meshes, and the video-to-pose pipeline that produces training data, will be released in [vips-datagen](https://github.com/honglin-c/vips-datagen) (coming soon).

### Running on your own rigged mesh

The model needs one rigged rest-pose mesh per character; no pose optimisation is required. `utils.create_dataset_test` turns rigged meshes into a `cond.npy`, which you then pass to `sample.generate` with `--cond_path`, naming each character with `--object_type`, as in [Inference](#inference). Both released test sets were built this way.

<details>
<summary>Input layout and command</summary>

The script reads the output of the reconstruction and rigging stages, laid out as

```
<raw_test_dir>/
  <category>/<Species>/<clip>/               # e.g. bipeds/Duck/000  (the <category> level is optional,
    sam3d/<frame>.{obj,glb}                  #   and an extra sam3/ level between <Species> and <clip> is accepted)
    sam3d_vertex_features/<frame>.npy        # per-vertex Diff3F features (optional)
    riganything/<frame>/<frame>.npz          # rig: joints, parents, skinning_weights, joint_features
```

Build one `cond.npy` entry per `<Species>___<clip>___<frame>` with

```shell
python -m utils.create_dataset_test \
  --raw_data_dir raw_test \
  --dataset_dir dataset/my_test_set \
  --train_dataset_dir dataset/train_set
```

* `--train_dataset_dir` points at the processed training set (the released one or your own). Test characters have no pose statistics of their own, so their `std` is set to the scalar standard deviation of the training set, read from its `cond.npy`.
* The reference meshes are copied into `<dataset_dir>/meshes/<category>/<Species>/<clip>/<frame>.<ext>` and stored in `cond.npy` as paths relative to `<dataset_dir>`, which the renderer resolves with `--dataset_root`. The released test sets name this folder `glbs/`.
* `metadata.txt` lists the number of characters per species and the training std scalar used.

</details>

<details>
<summary>Example: rebuilding a released test character from the raw data</summary>

The raw data of both released test sets is on [Hugging Face](https://huggingface.co/datasets/chl9797/vips-4d-motion) in the layout above, as one tar per species under `test_sets/raw/<set>/<category>/`. For example:

```shell
hf download chl9797/vips-4d-motion --repo-type dataset --local-dir raw_dl --include "test_sets/raw/test_unseen_species/quadrupeds/Bear.tar"
mkdir -p raw_test && tar -xf raw_dl/test_sets/raw/test_unseen_species/quadrupeds/Bear.tar -C raw_test
```

Then run `utils.create_dataset_test` on `raw_test` as above.

</details>

<details>
<summary>Fields of a <code>cond.npy</code> entry</summary>

| Key | Shape | Description |
| --- | --- | --- |
| `vertices`, `faces` | (V, 3), (F, 3) | Rest-pose mesh |
| `joints`, `parents` | (J, 3), (J,) | Rest-pose skeleton; the root has parent `-1` |
| `skinning_weights` | (V, J) | Linear blend skinning weights |
| `joint_features`, `vertex_features` | (J, 2048), (V, 2048) | Per-joint and per-vertex semantic features |
| `joint_relations`, `joints_graph_dist` | (J, J) | Skeleton graph relations and geodesic distances |
| `mean`, `std` | (J, 3) | Per-joint normalisation statistics |
| `mesh_path` | str | Textured reference mesh, relative to the folder of `cond.npy` (rendering only) |

</details>

### Building a training set

`utils.create_dataset` turns the output of the video-to-pose pipeline into a training set: a `cond.npy` and per-pose files.

<details>
<summary>Input layout and command</summary>

The script expects the pipeline output in the layout

```
<raw_data_dir>/
  <category>/<Species>/pose_optim_*/<clip_id>/     # e.g. quadrupeds/Camel/pose_optim_actionmesh_31_anchor_sam3d/000_00
    sam3d/<frame>.{obj,glb}                         # reconstructed mesh of the reference frame
    riganything/<frame>/<frame>.npz                 # rig: joints, parents, skinning_weights, joint_features
    ...                                             # optimised per-frame poses
  removed_static_clips.txt                          # optional: clips to skip, one <category>/<Species>/<run>/<clip_id> per line
```

Then run

```shell
python -m utils.create_dataset --raw_data_dir <raw_data_dir> --dataset_dir dataset/<name>
```

which writes `dataset/<name>/cond.npy` (one entry per character), `poses/` (one `.npy` per pose sample), `visualizations/` and a `metadata.txt` summary. Set `DATASET_DIR` in `param_utils.py` to `dataset/<name>` to train on it.

</details>

## Limitations

* ViPS relies on the input rig. Poor bone placement or skinning weights from the auto-rigger lead to poor poses, especially for non-biological objects and insects.
* Poses are random draws, not a curated selection. Some samples stay close to the rest pose, and some show stretched bones or implausible limb configurations. Sampling more poses and discarding unwanted ones is cheap.
* Motions that are rare in the generated videos, such as specific flight patterns, are under-represented in the pose space.
* There is no text or semantic control over the sampled poses, and soft bodies, topology changes and dynamics are not modelled.

## Citation

```bibtex
@article{chen2026vips,
    title   = {ViPS: Video-informed Pose Spaces for Auto-Rigged Meshes},
    author  = {Chen, Honglin and Pandey, Karran and Wu, Rundi and Gadelha, Matheus and Hold-Geoffroy, Yannick and Tewari, Ayush and Mitra, Niloy J. and Zheng, Changxi and Guerrero, Paul},
    journal = {ACM Transactions on Graphics (Proc. SIGGRAPH Asia 2026)},
    year    = {2026}
}
```

## Acknowledgments

This code base is adapted from [AnyTop](https://github.com/Anytop2025/Anytop), which builds on [MDM](https://github.com/GuyTevet/motion-diffusion-model), [GRPE](https://github.com/lenscloth/GRPE/tree/master) and [audiocraft](https://github.com/facebookresearch/audiocraft). Our data relies on [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) for mesh reconstruction, [RigAnything](https://github.com/Isabella98Liu/RigAnything) for auto-rigging and [Diff3F](https://github.com/niladridutt/Diffusion-3D-Features) for semantic features. We thank the authors for releasing their code.

## License

The code is released under the [MIT License](LICENSE). The checkpoint and data on Hugging Face come with their own terms: the processed data is released under CC BY 4.0, and its meshes are subject to the SAM License. See the [model card](https://huggingface.co/chl9797/vips) and the [dataset card](https://huggingface.co/datasets/chl9797/vips-4d-motion) for details. The dependencies of this code have their own licenses, which must also be followed.
