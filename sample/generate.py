# This code is based on https://github.com/openai/guided-diffusion
"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""
from utils.fixseed import fixseed
import os
import sys
import subprocess
import numpy as np
import torch
import random
from typing import Optional
from utils.parser_util import generate_args
from utils.model_util import create_model_and_diffusion_general_skeleton, load_model
from utils import dist_util
from data_loaders.truebones.truebones_utils.plot_script import (
    plot_general_skeleton_3d_pose,
    plot_mesh_with_skeleton,
    plot_two_meshes_with_skeleton,
)
from data_loaders.tensors import truebones_batch_collate
from data_loaders.truebones.truebones_utils.motion_process import convert_ric_to_xyz_np
from data_loaders.truebones.data.dataset import create_temporal_mask_for_window
from os.path import join as pjoin
from model.conditioners import T5Conditioner
import BVH
from InverseKinematics import animation_from_positions
from data_loaders.truebones.truebones_utils.get_opt import get_opt


def _run_render_npz_dir_to_png(
    in_dir: str,
    recursive: bool = False,
    out_dir: Optional[str] = None,
    overwrite: bool = False,
    suffix: str = "",
    dataset_root: Optional[str] = None,  # NEW: used to resolve relative NPZ['mesh_path']
    render_script: str = "utils/render_npz_dir_to_png.py",
):
    """
    Call the rendering script once after generation:
      python utils/render_npz_dir_to_png.py --in_dir <out_path> [--recursive] ...
    Uses the current Python interpreter (same env).

    NEW:
      - If dataset_root is provided, pass:
          --dataset_root <dataset_root>
        so the renderer can resolve NPZ['mesh_path'] as:
          dataset_root / mesh_path
    """
    cmd = [sys.executable, render_script, "--in_dir", in_dir]
    if out_dir is not None:
        cmd += ["--out_dir", out_dir]
    if recursive:
        cmd += ["--recursive"]
    if overwrite:
        cmd += ["--overwrite"]
    if suffix:
        cmd += ["--suffix", suffix]
    if dataset_root:
        cmd += ["--dataset_root", dataset_root]

    print("============================================================")
    print("[POST] Rendering NPZ -> PNG via:", " ".join(cmd))
    print("============================================================")
    subprocess.run(cmd, check=False)


def _as_npz_string(x: Optional[str]) -> np.ndarray:
    """
    Store a Python string into NPZ robustly.
    We use dtype=object so np.load(..., allow_pickle=True) recovers it.
    """
    if x is None:
        x = ""
    return np.array(x, dtype=object)


def main(args=None, cond_dict=None):
    if args is None:
        # args is None unless this method is called from another function (e.g. during training)
        args = generate_args()
    fixseed(args.seed)
    opt = get_opt(args.device)
    if cond_dict is None:
        if args.cond_path:
            cond_dict = np.load(args.cond_path, allow_pickle=True).item()
        else:
            cond_dict = np.load(opt.cond_file, allow_pickle=True).item()

    out_path = args.output_dir
    name = os.path.basename(os.path.dirname(args.model_path))
    niter = os.path.basename(args.model_path).replace("model", "").replace(".pt", "")
    fps = opt.fps
    n_frames = int(args.motion_length * fps)
    print(f"generating motions of length {n_frames} frames")
    max_joints = opt.max_joints
    dist_util.setup_dist(args.device)
    device = dist_util.dev()

    object_types = args.object_type
    if object_types is None:
        keys = list(cond_dict.keys())
        if len(keys) == 0:
            raise ValueError("cond_dict is empty; cannot sample object types.")
        k = int(getattr(args, "object_num", 0) or 0)
        if k <= 0:
            raise ValueError("args.object_num must be > 0 when args.object_type is None.")
        if k > len(keys):
            k = len(keys)
            print(f"[WARNING] args.object_num is larger than available object types. Set to {k}.")
        object_types = random.sample(keys, k)  # unique random keys

    if out_path == "":
        out_path = os.path.join(
            os.path.dirname(args.model_path),
            "samples_{}_{}_seed{}".format(name, niter, args.seed),
        )
    os.makedirs(out_path, exist_ok=True)
    args.batch_size = len(object_types)  # one batch containing all requested object types

    print("Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion_general_skeleton(args)

    print(f"Loading checkpoints from [{args.model_path}]...")
    state_dict = torch.load(args.model_path, map_location="cpu")
    load_model(model, state_dict)

    print("Loading T5 model")
    t5_conditioner = T5Conditioner(
        name=args.t5_name,
        finetune=False,
        word_dropout=0.0,
        normalize_text=False,
        device=str(device),
    )
    model.to(device)
    model.eval()  # disable random masking
    _, model_kwargs = create_condition(
        object_types,
        cond_dict,
        n_frames,
        args.temporal_window,
        t5_conditioner=t5_conditioner,
        max_joints=opt.max_joints,
        feature_len=opt.feature_len,
    )

    out_anim = None

    # ============== sample (NO plotting inside loop) =============
    for rep_i in range(args.num_repetitions):
        print(f"### Sampling [repetitions #{rep_i}]")
        sample_fn = diffusion.p_sample_loop

        sample = sample_fn(
            model,
            (args.batch_size, max_joints, model.feature_len, n_frames),
            clip_denoised=False,
            model_kwargs=model_kwargs,
            skip_timesteps=0,
            init_image=None,
            progress=True,
            dump_steps=None,
            noise=None,
            const_noise=False,
        )

        tpose_first_frame = model_kwargs["y"]["tpos_first_frame"]
        std = model_kwargs["y"]["std"]
        mean = model_kwargs["y"]["mean"]
        tpose_first_frame = tpose_first_frame * (std + 1e-6) + mean
        tpose_first_frame = torch.nan_to_num(tpose_first_frame)

        sample_plot = sample.cpu().clone()
        sample_plot = sample_plot * (std[:, :, : opt.feature_len, None] + 1e-6) + mean[:, :, : opt.feature_len, None]
        sample_plot = torch.nan_to_num(sample_plot)

        with torch.no_grad():
            _, skinning_tpose = diffusion.lbs_3d_interp_loss(
                pred_motion=tpose_first_frame.unsqueeze(-1).to(device),
                spat_mask=model_kwargs["y"]["joints_mask"][:, :, :, 1, 1:].to(device),
                vertices=model_kwargs["y"]["vertices"].to(device),
                skinning_weights=model_kwargs["y"]["skinning_weights"].to(device),
                parents=model_kwargs["y"]["parents"].to(device),
                tpos_first_frame=tpose_first_frame.unsqueeze(-1).to(device),
                vertices_target=model_kwargs["y"]["vertices"].unsqueeze(1).to(device),
                vertices_mask=model_kwargs["y"]["vertices_mask"].to(device),
                vertex_area_weights=model_kwargs["y"]["vertex_area_weights"].to(device),
                n_vertices=model_kwargs["y"]["n_vertices"].to(device),
                faces=model_kwargs["y"]["faces"].to(device),
                return_skinning_results=True,
                use_raw_xyz=False,
            )
            vertices_tpose = skinning_tpose["vertices_pred"].cpu().numpy()  # (B, T, V, 3)

            _, skinning_deformed = diffusion.lbs_3d_interp_loss(
                pred_motion=sample_plot.to(device),
                spat_mask=model_kwargs["y"]["joints_mask"][:, :, :, 1, 1:].to(device),
                vertices=model_kwargs["y"]["vertices"].to(device),
                skinning_weights=model_kwargs["y"]["skinning_weights"].to(device),
                parents=model_kwargs["y"]["parents"].to(device),
                tpos_first_frame=tpose_first_frame.unsqueeze(-1).to(device),
                vertices_target=model_kwargs["y"]["vertices"].unsqueeze(1).to(device),
                vertices_mask=model_kwargs["y"]["vertices_mask"].to(device),
                vertex_area_weights=model_kwargs["y"]["vertex_area_weights"].to(device),
                n_vertices=model_kwargs["y"]["n_vertices"].to(device),
                faces=model_kwargs["y"]["faces"].to(device),
                return_skinning_results=True,
                use_raw_xyz=False,
            )
            vertices_deformed = skinning_deformed["vertices_pred"].cpu().numpy()  # (B, T, V, 3)

        # Recover XYZ *positions* from matrix representation
        bs, max_joints_, n_feats, n_frames_ = sample.shape
        for i, motion in enumerate(sample):
            n_joints = model_kwargs["y"]["n_joints"][i].item()
            motion = motion[:n_joints]
            object_type = model_kwargs["y"]["object_type"][i]
            parents = model_kwargs["y"]["parents"][i].cpu().numpy()[:n_joints]

            mean_i = cond_dict[object_type]["mean"][None, :, : opt.feature_len]
            std_i = cond_dict[object_type]["std"][None, :, : opt.feature_len]

            motion = motion.cpu().permute(2, 0, 1).numpy() * std_i + mean_i
            global_positions = convert_ric_to_xyz_np(motion)

            name_pref = "%s_rep_%d" % (object_type, rep_i)
            existing_npy_files = [
                filename for filename in os.listdir(out_path)
                if filename.startswith(name_pref) and filename.endswith(".npy")
            ]
            existing_mp4_files = [
                filename for filename in os.listdir(out_path)
                if filename.startswith(name_pref) and filename.endswith(".mp4")
            ]
            npy_name = name_pref + "_#%d.npy" % (len(existing_npy_files))
            bvh_name = name_pref + "_#%d.bvh" % (len(existing_mp4_files))

            if out_anim is not None:
                BVH.save(pjoin(out_path, bvh_name), out_anim, cond_dict[object_type]["joints_names"])
            print("repetition #" + str(rep_i) + " ,created motion: " + npy_name)

            png_pref = f"{object_type}_rep_{rep_i}"
            existing_png = [f for f in os.listdir(out_path) if f.startswith(png_pref) and f.endswith(".png")]
            idx = len(existing_png)

            # NEW: pull mesh_path from cond_dict if presents
            mesh_path_str = cond_dict.get(object_type, {}).get("mesh_path", "")
            mesh_path_np = _as_npz_string(mesh_path_str)

            with torch.no_grad():
                vertices_mask_i = model_kwargs["y"]["vertices_mask"][i].squeeze(0).squeeze(0).cpu().numpy()
                vertices_deformed_i = vertices_deformed[i, vertices_mask_i, :, 0]  # (V, 3)
                faces = model_kwargs["y"]["faces"][i].cpu().numpy()

                # ---- NO plot_mesh_with_skeleton here ----
                # Export the skeleton + mesh as NPZ for later rendering
                npz_path = pjoin(out_path, f"{png_pref}_mesh_#{idx}.npz")
                np.savez(
                    npz_path,
                    vertices=vertices_deformed_i,
                    faces=faces,
                    joints=global_positions[0],
                    parents=parents,
                    mesh_path=mesh_path_np,  # <-- NEW
                )
                print("repetition #" + str(rep_i) + " ,created mesh npz: " + os.path.basename(npz_path))

                # Export the deformed mesh as obj (keep if you still want it)
                obj_name = f"{png_pref}_#{idx}.obj"
                with open(pjoin(out_path, obj_name), "w") as f:
                    for v in vertices_deformed_i:
                        f.write(f"v {v[0]} {v[1]} {v[2]}\n")
                    for face in faces + 1:
                        f.write(f"f {face[0]} {face[1]} {face[2]}\n")
                print("repetition #" + str(rep_i) + " ,created deformed mesh obj: " + obj_name)

                # Also export t-pose once (as NPZ/OBJ); render later
                if rep_i == 0:
                    global_positions_tpose = convert_ric_to_xyz_np(cond_dict[object_type]["joints"][None, :, :])

                    tpose_npz = pjoin(out_path, f"{object_type}_tpose_mesh.npz")
                    np.savez(
                        tpose_npz,
                        vertices=vertices_tpose[i][vertices_mask_i, :, 0],
                        faces=faces,
                        joints=global_positions_tpose[0],
                        parents=parents,
                        mesh_path=mesh_path_np,  # <-- NEW
                    )
                    print("created t-pose mesh npz: " + os.path.basename(tpose_npz))

                    obj_name = f"{object_type}_tpose_mesh.obj"
                    with open(pjoin(out_path, obj_name), "w") as f:
                        for v in vertices_tpose[i][vertices_mask_i, :, 0]:
                            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
                        for face in faces + 1:
                            f.write(f"f {face[0]} {face[1]} {face[2]}\n")
                    print("created t-pose deformed mesh obj: " + obj_name)

    # ============== POST: render everything in out_path =============
    # This will render all *.npz under out_path to PNGs with the same stem.
    cond_path = getattr(args, "cond_path", None)
    dataset_path = os.path.dirname(cond_path) if cond_path else os.path.dirname(opt.cond_file)
    if os.environ.get("ANYTOP_SKIP_RENDER", "0").strip().lower() in {"1", "true", "yes"}:
        print("[POST] Skipping NPZ -> PNG render because ANYTOP_SKIP_RENDER=1")
    else:
        _run_render_npz_dir_to_png(
            in_dir=out_path,
            recursive=False,      # set True if your out_path contains subfolders with npz
            out_dir=None,         # or set a separate PNG output folder
            overwrite=True,       # set True to re-render existing PNGs
            suffix="",            # optionally "_mesh" etc; empty matches your script default
            dataset_root=dataset_path,  # dataset root for resolving relative mesh paths in NPZ['mesh_path']
            render_script="utils/render_npz_dir_to_png.py",
        )

    return out_path


def encode_joints_names(joints_names, t5_conditioner):  # joints names should be padded with None to be of max_len
    names_tokens = t5_conditioner.tokenize(joints_names)
    embs = t5_conditioner(names_tokens)
    return embs


def create_condition(object_types, cond_dict, n_frames, temporal_window, t5_conditioner, max_joints, feature_len):
    batches = list()
    for object_type in object_types:
        batch = list()
        # motion, m_length, parents, joints_perm, inv_joints_perm, tpos_first_frame, offsets,
        # self.temporal_mask_template, joints_graph_dist, joints_relations, object_type, joints_names
        parents = cond_dict[object_type]["parents"]
        parents[0] = -1  # root has no parent
        n_joints = len(parents)
        mean = cond_dict[object_type]["mean"][:, :feature_len]
        std = cond_dict[object_type]["std"][:, :feature_len]
        tpos_first_frame = cond_dict[object_type]["joints"][:, :feature_len]
        tpos_first_frame = (tpos_first_frame - mean) / (std + 1e-6)
        tpos_first_frame = np.nan_to_num(tpos_first_frame)
        joint_relations = cond_dict[object_type]["joint_relations"]
        joints_graph_dist = cond_dict[object_type]["joints_graph_dist"]
        joints_names_embs = (
            cond_dict[object_type]["joint_features"]
            if "joint_features" in cond_dict[object_type]
            else np.zeros((n_joints, 2048))
        )
        
        if tpos_first_frame.shape[0] > max_joints:
            print(f"[WARNING] Skipping object type '{object_type}' because it has {tpos_first_frame.shape[0]} joints, exceeding max_joints={max_joints}.")
            continue  # skip this object type if it has more joints than max_joints

        batch.append(np.zeros((n_frames, n_joints, feature_len)))
        batch.append(n_frames)
        batch.append(parents)
        batch.append(tpos_first_frame)
        batch.append(create_temporal_mask_for_window(temporal_window, n_frames))
        batch.append(joints_graph_dist)
        batch.append(joint_relations)
        batch.append(object_type)
        batch.append(joints_names_embs)

        if cond_dict[object_type].get("vertices", None) is not None:  # only needed during training
            vertices = cond_dict[object_type]["vertices"]
            faces = cond_dict[object_type]["faces"]
            skinning_weights = cond_dict[object_type]["skinning_weights"]
            vertices_target = np.zeros((n_frames, vertices.shape[0], 3))  # dummy value
            vertex_area_weights = np.zeros((vertices.shape[0],))  # dummy value
            batch.append(vertices)
            batch.append(faces)
            batch.append(skinning_weights)
            batch.append(vertices_target)
            batch.append(vertex_area_weights)

        batch.append(mean)
        batch.append(std)
        batch.append(max_joints)
        batches.append(batch)

    return truebones_batch_collate(batches)


if __name__ == "__main__":
    main()
