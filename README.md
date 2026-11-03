# ViPS: Video-informed Pose Spaces for Auto-Rigged Meshes

The official PyTorch implementation of **"ViPS: Video-informed Pose Spaces for Auto-Rigged Meshes"** (ACM Transactions on Graphics, Proc. SIGGRAPH Asia 2026).

[**Project page**](https://honglin-c.github.io/vips/) | [**arXiv**](https://arxiv.org/abs/2604.17623) | [**Checkpoint**](https://drive.google.com/drive/folders/13DRgngLgER5OGj6qKnulE481BPQ4f0fE?usp=sharing) | [**Dataset, test sets & training set**](https://huggingface.co/datasets/chl9797/vips-4d-motion)

![teaser](https://honglin-c.github.io/vips/assets/vips_teaser_v2.png)

> **Note: this is a pre-release.** Code cleanup, the data pipeline and further documentation will follow in the coming days / weeks. Interfaces may still change; please open an issue if something does not work.

ViPS is a feed-forward model that lifts a static auto-rigged mesh into a plausible, editable pose manifold by distilling motion priors from a pretrained video diffusion model. Given a mesh with a skeleton and skinning weights, ViPS samples diverse, plausible poses for it, including for species and characters never seen during training.

The model is a diffusion model over joint poses conditioned on the mesh geometry and skeleton. The training data is built by generating videos of rigged meshes with image-to-video models, reconstructing per-frame meshes, extracting skeletons, and optimizing poses. This repository contains the pose diffusion model: data preprocessing, training, and inference.

## Getting started

This code was tested on Ubuntu 22.04 and requires:

* Python 3.8
* conda or miniconda
* a CUDA-capable GPU (one is enough)

### 1. Set up the environment

```shell
conda env create -f environment.yaml
conda activate vips
pip install git+https://github.com/inbar-2344/Motion.git
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
```

[Motion](https://github.com/inbar-2344/Motion) provides the BVH utilities and [nvdiffrast](https://github.com/NVlabs/nvdiffrast) is used only to render the sampled poses; neither is on PyPI, hence the two extra installs.

### 2. Download the pretrained checkpoint and test sets

The checkpoint and the two processed test sets, `test_seen_species.zip` (3.5 GB) and `test_unseen_species.zip` (1.9 GB), are in our [Google Drive folder](https://drive.google.com/drive/folders/13DRgngLgER5OGj6qKnulE481BPQ4f0fE?usp=sharing) under `checkpoints/` and `data/test_set/`. Download them by hand, or with [gdown](https://github.com/wkentaro/gdown):

```shell
pip install gdown
gdown --folder 1A0UbhZ6GHCjiFtD2wOwPhU2tKuAIcwwF -O save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128
gdown 1-8YgDQa6b7FidAfO15XwBwZuEQb9TUeW -O test_seen_species.zip
gdown 1oisl1mUD_Tfu1qAdh7hfbqwCWgbw5Pv9 -O test_unseen_species.zip
mkdir -p dataset
unzip -q test_seen_species.zip && mv eccv_train dataset/test_seen_species
unzip -q test_unseen_species.zip && mv eccv_test dataset/test_unseen_species
```

so that the layout matches:

```
save/
  all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/
    args.json
    model000500000.pt
dataset/
  test_seen_species/    # test set: unseen individuals of species SEEN during training (238 characters, 72 species)
    cond.npy            # skeleton, mesh, skinning weights and features for every character
    metadata.txt
    glbs/               # textured reference meshes, used only for rendering
  test_unseen_species/  # test set: unseen individuals of species UNSEEN during training (132 characters, 42 species)
    cond.npy
    metadata.txt
    glbs/
```

Both sets are test sets. Neither contains characters used in training: `test_seen_species` holds new individuals of species the model was trained on, and `test_unseen_species` holds individuals of species the model never saw. The raw, unprocessed data behind them (reference image, SAM 3D mesh and RigAnything rig of every character) and the processed training set are in the [ViPS dataset on Hugging Face](https://huggingface.co/datasets/chl9797/vips-4d-motion); neither is needed for inference.

`args.json` must sit next to the checkpoint: the sampling scripts read the model and diffusion hyper-parameters from it.

## Inference: sampling poses for a rigged mesh

Every character in a dataset is identified by an object key of the form `<Species>___<individual>___<frame>`, e.g. `Bear___000_00___0000`. All keys available in a set are the keys of its `cond.npy`.

To sample poses for one or more characters:

```shell
python -m sample.generate \
  --model_path save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/model000500000.pt \
  --cond_path dataset/test_unseen_species/cond.npy \
  --object_type Bear___000_00___0000 Mink___001_00___0000 \
  --num_repetitions 10 \
  --output_dir save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/0_samples000500000_test
```

* `--object_type` one or more object keys from `cond.npy`. All requested characters are sampled in a single batch.
* `--num_repetitions` number of poses to sample per character.
* `--cond_path` path to the `cond.npy` of the set the characters come from. If omitted, the default training set in `data_loaders/truebones/truebones_utils/param_utils.py` is used.
* `--output_dir` where to write results. If empty, a `samples_*` directory is created next to the checkpoint.
* `--seed` and `--device` work as usual.

To sample random characters instead of naming them, use `--object_num`:

```shell
python -m sample.generate \
  --model_path save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/model000500000.pt \
  --cond_path dataset/test_unseen_species/cond.npy \
  --object_num 10 \
  --num_repetitions 10 \
  --output_dir save/all_100_v3_resample_dataset_truebones_bs_32_latentdim_128/0_samples000500000_test_all_20
```

### Outputs

For each character and repetition the script writes to `--output_dir`:

* `<key>_rep_<r>_#0.obj` the mesh deformed to the sampled pose with linear blend skinning
* `<key>_rep_<r>_mesh_#0.npz` posed vertices, faces, joint positions, parents, and the reference mesh path
* `<key>_tpose_mesh.{obj,npz}` the rest pose, written once per character
* `<key>_rep_<r>_mesh_#0.png` a render of the posed mesh with the skeleton overlaid
* `<key>_rep_<r>_mesh_#0_tex.png` a render of the posed textured mesh, using the reference mesh from `glbs/`

Rendering runs once after sampling by calling `utils/render_npz_dir_to_png.py` on the output directory. Set `VIPS_SKIP_RENDER=1` to skip it, and rerun the renderer later:

```shell
python utils/render_npz_dir_to_png.py --in_dir <output_dir> --dataset_root dataset/test_unseen_species --overwrite
```

### Rendering with Blender

The figures in the paper were rendered with Blender rather than with the quick preview renderer above. The Blender pipeline lives in [`blender_render/`](blender_render/README.md) and renders every sample as a textured mesh with the skeleton overlaid, from two viewpoints, directly from the output directory of `sample.generate`:

```shell
python blender_render/render_samples.py --input_dir <output_dir> --output_dir <render_dir>
```

It requires [Blender](https://www.blender.org/download/) 4.x. See [blender_render/README.md](blender_render/README.md) for setup, options and the GLB export.

### Test characters

Every character in both test sets is an individual the model has not seen. To evaluate generalisation to new individuals of known species, sample from `test_seen_species`; to evaluate generalisation to entirely new species, sample from `test_unseen_species`. Remember to pass the matching `--cond_path`. A few object keys to try are listed below.

<details>
<summary>Show details</summary>

Unseen individuals of species seen during training (`--cond_path dataset/test_seen_species/cond.npy`):

```
Alien___002___0000 Armadillo___000_00___0000 Bat___001___0000 Camel___000_00___0000
Capybara___000_00___0000 Child___000___0000 Eagle___000___0000 Flamingo___000___0000
Fish___000___0000 Giraffe___000_00___0000 Ostrich___001___0000 Owl___003___0000
Pangolin___000_00___0000 Werewolf___002___0000
```

Unseen individuals of species unseen during training (`--cond_path dataset/test_unseen_species/cond.npy`):

```
Batman___003___0000 Bear___000_00___0000 Ferret___001_00___0000 Mink___001_00___0000
Ninja___002___0000 Rabbit___001___0000 Rabbit___002___0000 Rabbit___003___0000
Weasel___001_00___0000
```

</details>

## Inference on your own rigged mesh

The model only needs, per character, what is stored in a `cond.npy` entry. The fields and the scripts that produce them are listed below.

<details>
<summary>Show details</summary>

| key | shape | description |
| --- | --- | --- |
| `vertices`, `faces` | (V, 3), (F, 3) | rest-pose mesh |
| `joints`, `parents` | (J, 3), (J,) | rest-pose skeleton; the root has parent `-1` |
| `skinning_weights` | (V, J) | linear blend skinning weights |
| `joint_features`, `vertex_features` | (J, 2048), (V, 2048) | per-joint and per-vertex semantic features |
| `joint_relations`, `joints_graph_dist` | (J, J) | skeleton graph relations and geodesic distances |
| `mean`, `std` | (J, 3) | per-joint normalisation statistics |
| `mesh_path` | str | path of the textured reference mesh, relative to the directory of `cond.npy` (rendering only) |

Meshes in our data are auto-rigged with [RigAnything](https://github.com/Isabella98Liu/RigAnything) and the semantic features are computed with [Diff3F](https://github.com/niladridutt/Diffusion-3D-Features). The scripts that run this rigging and feature-extraction pipeline on new meshes live in [scripts_run_all/testset](https://github.com/honglin-c/pose-video-datagen/tree/main/scripts_run_all/testset) of our data-generation repository. Their output is turned into `cond.npy` entries by the test-set creation script described in Preparing a test set below, which only needs a rest-pose mesh and its rig per character. Once a `cond.npy` exists, pass it with `--cond_path` and name the character with `--object_type`.

</details>

## Training

Training needs the processed training set, `all_100_processed_v3.zip` (1.3 GB) under `data/training_set/` of the [Google Drive folder](https://drive.google.com/drive/folders/13DRgngLgER5OGj6qKnulE481BPQ4f0fE?usp=sharing), and runs with `python -m train.train_vips`. The download, the exact command used for the released checkpoint and all options are described below.

<details>
<summary>Show details</summary>

Download and extract the processed training set into `dataset/all_100_processed_v3/`:

```shell
gdown 1HbJl9nfUszN3LRSVkaLYpii-urDw3sP7 -O all_100_processed_v3.zip
unzip -q all_100_processed_v3.zip -d dataset
```

The folder holds `cond.npy` (one entry per character), `poses/` (one `.npy` per pose sample) and `metadata.txt`. Training reads the processed dataset from `DATASET_DIR` in `data_loaders/truebones/truebones_utils/param_utils.py`, which points at `dataset/all_100_processed_v3` by default; change it to train on your own processed set (see Preparing the training data).

To train from scratch:

```shell
python -m train.train_vips \
  --model_prefix all_100_v3_resample \
  --lambda_simple 1e0 --lambda_reg 1e1 \
  --batch_size 32 --device 0 \
  --save_interval 5000 \
  --gen_during_training --gen_num_repetitions 6 --gen_num_samples 3
```

The released checkpoint was not trained from scratch with this command. Due to time constraints it was resumed from step 260k of an earlier run that used the same settings but no pose-magnitude resampling of the training data. The exact command used was:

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

Checkpoints are written to `save/<model_prefix>_dataset_truebones_bs_<batch_size>_latentdim_<latent_dim>/model<step>.pt`.

* All options are defined in `utils/parser_util.py`.
* `--lambda_simple` weights the diffusion denoising loss, `--lambda_reg` the skeleton regularisation loss. `--lambda_lbs` and `--lambda_bone_rot` add a skinned-vertex loss and a bone-rotation loss.
* `--gen_during_training` samples poses for every saved checkpoint so training can be monitored visually; it slows training down.
* `--resume_checkpoint <path/to/model.pt>` resumes from a checkpoint, and `--overwrite` allows reusing an existing save directory.
* `--balanced` activates the balancing sampler that samples all characters equally often.
* `--ml_platform_type {NoPlatform, WandBPlatform, TensorboardPlatform}` logs to nothing (default), [WandB](https://wandb.ai/site/) or [Tensorboard](https://www.tensorflow.org/tensorboard). WandB reads its credentials and target from the environment variables `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` (the project defaults to `vips`).
* `--device` selects the GPU.

</details>

## Preparing the training data

The training set is built from the output of our video-to-pose data pipeline: an image-to-video model animates each rigged mesh, per-frame meshes and skeletons are reconstructed, and the pose of the rig is optimised to match every frame. `utils.create_dataset` turns that output into a `cond.npy` and per-pose files; the expected layout is described below.

<details>
<summary>Show details</summary>

The dataset creation script expects the pipeline output in a directory tree of the form

```
<raw_data_dir>/
  <category>/<Species>/pose_optim_*/<clip_id>/     # e.g. quadrupeds/Camel/pose_optim_actionmesh_31_anchor_sam3d/000_00
    sam3d/<frame>.{obj,glb}                         # reconstructed mesh of the reference frame
    riganything/<frame>/<frame>.npz                 # rig: joints, parents, skinning_weights, joint_features
    ...                                             # optimised per-frame poses
  removed_static_clips.txt                          # optional: clips to skip, one <category>/<Species>/<run>/<clip_id> per line
```

Then run:

```shell
python -m utils.create_dataset --raw_data_dir <raw_data_dir> --dataset_dir dataset/<name>
```

which writes `dataset/<name>/cond.npy` (one entry per character), `poses/` (one `.npy` per pose sample) and `visualizations/`, plus a `metadata.txt` summary. Set `DATASET_DIR` in `param_utils.py` to `dataset/<name>` to train on it.

</details>

## Preparing a test set

Test characters need no pose optimisation: a single rigged rest-pose mesh per character is enough. Both released test sets were built this way; `utils.create_dataset_test` builds the `cond.npy` as described below.

<details>
<summary>Show details</summary>

The test-set creation script reads the raw output of the reconstruction and rigging stages of the pipeline, laid out as

```
<raw_test_dir>/
  <category>/<Species>/<clip>/               # e.g. bipeds/Duck/000  (the <category> level is optional,
    sam3d/<frame>.{obj,glb}                  #   and an extra sam3/ level between <Species> and <clip> is accepted)
    sam3d_vertex_features/<frame>.npy        # per-vertex Diff3F features (optional)
    riganything/<frame>/<frame>.npz          # rig: joints, parents, skinning_weights, joint_features
```

The raw data of both released test sets is on [Hugging Face](https://huggingface.co/datasets/chl9797/vips-4d-motion) in this layout, as one tar per species under `test_sets/raw/<set>/<category>/`, e.g.

```shell
pip install -U huggingface_hub
hf download chl9797/vips-4d-motion --repo-type dataset --local-dir raw_dl --include "test_sets/raw/test_unseen_species/quadrupeds/Bear.tar"
mkdir -p raw_test && tar -xf raw_dl/test_sets/raw/test_unseen_species/quadrupeds/Bear.tar -C raw_test
```

The script builds one `cond.npy` entry per `<Species>___<clip>___<frame>`:

```shell
python -m utils.create_dataset_test \
  --raw_data_dir raw_test \
  --dataset_dir dataset/my_test_set \
  --train_dataset_dir dataset/all_100_processed_v3
```

* `--train_dataset_dir` must point at the processed training set (the released one, or your own). Test characters have no pose statistics of their own, so their `std` is set to the scalar standard deviation of the training set, read from its `cond.npy`.
* The reference meshes are copied into `<dataset_dir>/meshes/<category>/<Species>/<clip>/<frame>.<ext>` and stored in `cond.npy` as a path relative to `<dataset_dir>`, which is what the renderer resolves with `--dataset_root`. The released test sets use the folder name `glbs/` for the same purpose.
* `metadata.txt` lists the number of characters per species and the training std scalar that was used.

The resulting `cond.npy` is passed to the sampling scripts with `--cond_path`, exactly as in the Inference section.

</details>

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

This code base is adapted from [AnyTop](https://github.com/Anytop2025/Anytop), which in turn builds on [MDM](https://github.com/GuyTevet/motion-diffusion-model), [GRPE](https://github.com/lenscloth/GRPE/tree/master) and [audiocraft](https://github.com/facebookresearch/audiocraft). We thank the authors for releasing their code. Our data pipeline relies on [RigAnything](https://github.com/Isabella98Liu/RigAnything) for auto-rigging and [Diff3F](https://github.com/niladridutt/Diffusion-3D-Features) for semantic features.

## License

This code is distributed under an [MIT LICENSE](LICENSE).
Note that our code depends on other libraries that have their own respective licenses that must also be followed.
