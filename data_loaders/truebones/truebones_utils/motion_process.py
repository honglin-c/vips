import BVH
from Animation import *
from InverseKinematics import animation_from_positions
import numpy as np 
import os 
from os.path import join as pjoin
from pathlib import Path
from Quaternions import Quaternions
import re
import random
import math
import statistics
import torch
import bisect
import re 
import shutil
from data_loaders.truebones.truebones_utils.param_utils import HML_AVG_BONELEN, DATASET_DIR, MAX_JOINTS, MAX_PATH_LEN, RAW_DATA_DIR, POSE_DIR, RIGS_DIR, VIS_DIR, TEST_DATASET_DIR, TEST_RAW_DATA_DIR
from utils.rotation_conversions import rotation_6d_to_matrix_np
import trimesh

################## Data Generation #####################

          
""" put skeleton on ground (xz plane) """
def put_on_ground(anim, ground_height=None):
    if ground_height is None:
        t_pos_global_positions = positions_global(anim)
        ground_height = t_pos_global_positions.min(axis=0).min(axis=0)[1]
    new_positions = anim.positions.copy()
    new_positions[:, 0, 1] -= ground_height
    new_offsets = anim.offsets.copy()
    new_offsets[0, 1] -= ground_height
    new_anim = Animation(anim.rotations.copy(), new_positions, anim.orients.copy(), new_offsets, anim.parents.copy())
    return new_anim, ground_height

""" move motion s.t root xz are at origin on first frame"""
def move_xz_to_origin(anim, root_pose_init_xz=None):
    if root_pose_init_xz is None:
        root_pos_init = anim.positions[0]
        root_pose_init_xz = root_pos_init[0] * np.array([1, 0, 1])
    new_positions = anim.positions.copy()
    new_positions[:, 0] -= root_pose_init_xz
    new_offsets = anim.offsets.copy()
    new_offsets[0] -= root_pose_init_xz
    new_anim = Animation(anim.rotations.copy(), new_positions, anim.orients.copy(), new_offsets, anim.parents.copy())
    return new_anim, root_pose_init_xz

"""" rotate the motion to initially face z+, ground at xz axis (negative y is below ground)"""
def rotate_to_hml_orientation(anim, object_type, face_joints=None):
    global_pos = positions_global(anim)
    qs_rot = get_root_quat(global_pos, object_type, face_joint_indx=face_joints)[0]
    new_rots = anim.rotations.copy()
    new_rots[:, 0] = qs_rot.repeat(new_rots.shape[0], axis=0) * new_rots[:, 0]
    new_pos = anim.positions.copy()
    new_pos[:, 0] = qs_rot.repeat(new_rots.shape[0], axis=0) * new_pos[:, 0]
    new_anim = Animation(new_rots, new_pos, anim.orients.copy(), anim.offsets.copy(), anim.parents.copy())
    return new_anim

""" scale skeleton s.t longest armature is of length HML_AVG_BONELEN """
def scale(anim, scale_factor=None):
    if scale_factor is None:
        lengths = offset_lengths(anim)
        mean_len = statistics.mean(lengths)
        scale_factor = HML_AVG_BONELEN/mean_len
    new_anim = Animation(anim.rotations.copy(), anim.positions * scale_factor ,anim.orients.copy(), anim.offsets * scale_factor,
                         anim.parents.copy())
    return new_anim, scale_factor

""" returns policy for extracting kinematic chains from parent array, 
in attempt to divide the skeleton to meaningful kinchains. h_first mean the head joints are at the 
beggining of the parent array"""
def object_policy(obj):
    if obj in ["Mousey_m", "MouseyNoFingers", "Scorpion", "Raptor2"]:
        return "l_first"
    else:
        return "h_first"

""" computes mean and std for a list of motions """
def get_mean_std(data):
    if len(data) > 0:
        Mean = data.mean(axis=0) # (Joints, 3)
        Std = data.std(axis=0) # # (Joints, 3)
        return Mean, Std

""" compures Relations and Distance marices"""
def create_topology_edge_relations(parents, max_path_len = 5): # joint j+1 contains len(j, j+1)
    edge_types = {'self':0, 'parent':1, 'child':2, 'sibling':3, 'no_relation':4, 'end_effector':5, 'ts_token_conn': 6}
    n = len(parents)
    topo_rel = np.zeros((n, n))
    edge_rel = np.ones((n, n)) * edge_types['no_relation'] 
    for i in range(n):
        parent = parents[i]
        ee = True
        for j in range(n):
            parent_j = parents[j]
            """Update edge type"""
            edge_type = edge_types['no_relation']
            if i == j: #self
                edge_type = edge_types['self'] 
            elif parent_j == i: #child
                ee=False
                edge_type = edge_types['child']
            elif j == parent: #parent
                edge_type = edge_types['parent'] 
            elif parent_j == parent: #sibling
                edge_type = edge_types['sibling']
            edge_rel[i, j] = edge_type

            """Update path length type"""
            
            if i == j:
                topo_rel[i, j] = 0      
            elif j < i:
                topo_rel[i, j] = topo_rel[j, i]
            elif parent_j == i: # parent-child relation
                topo_rel[i, j] = 1
            else: #any other 
                topo_rel[i, j] = topo_rel[i, parent_j] + 1
        if ee:
            edge_rel[i, i] = edge_types['end_effector']
            
    topo_rel[topo_rel > max_path_len] = max_path_len
    return edge_rel, topo_rel


def _load_obj_vertices_faces(obj_path: str):
    """
    Load vertices/faces from an OBJ file.
    Uses trimesh (robust). Returns (V, F) as numpy arrays.
    """
    m = trimesh.load(obj_path, force="mesh", process=False)
    # sometimes trimesh can return a Scene; unify
    if hasattr(m, "geometry") and not hasattr(m, "vertices"):
        # Scene -> concatenate
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    V = np.asarray(m.vertices, dtype=np.float32)
    F = np.asarray(m.faces, dtype=np.int64)
    return V, F


def extract_action(folder_name):
    # Example: "Tyranno___Attack2_921_frame0061" → "Attack2"
    parts = folder_name.split("___")
    if len(parts) < 2:
        return None
    middle = parts[1]  # "Attack2_921_frame0061"
    return middle.split("_")[0]  # "Attack2"

"""
creates processed tensors for ONE clip (category/species, clip_id), using the NEW layout:

  RAW_DATA_DIR/<category>/<species>/pose_optim_<run_name>/<clip_id>/
    optimized_joints.npy
    vertices_optim.npy (optional)
    vertices_target.npy (optional)
    inputs/
      rig.npz   <-- per-clip rig (rest mesh + skeleton + weights)

Arguments:
  object_type : relative path like "<category>/<species>/pose_optim_<run_name>" (relative to RAW_DATA_DIR)
  video_id    : clip id folder name like "000_00"
"""
def process_object(
    object_type,   # e.g. "bipeds/Cassowary/pose_optim_actionmesh_31_anchor_sam3d"
    video_id,      # e.g. "000_00"
    files_counter,
    frames_counter,
    max_joints,
    squared_positions_error,
    raw_data_dir=RAW_DATA_DIR,   # <-- NEW: default macro, override-able
    dataset_dir=DATASET_DIR,        # <-- still default macro
    category: str = "__nocat__",         # NEW: used to build glbs layout
    mesh_subdir: str = "glbs",            # NEW: fixed name requested
    store_rel_paths_in_cond: bool = True # NEW: store mesh_path relative to test_dataset_dir
):
    object_cond = dict()

    # object_type: <cat>/<species>/pose_optim_<run>
    parts = object_type.split(os.sep)
    if len(parts) < 3 or not parts[-1].startswith("pose_optim_"):
        print(f"[process_object] Bad object_type (expected <cat>/<species>/pose_optim_*): {object_type} -> skip")
        return files_counter, frames_counter, max_joints, object_cond

    cat = parts[-3]
    species = parts[-2]
    run_name = parts[-1]  # "pose_optim_..."

    # ----------------------------
    # per-clip root
    # ----------------------------
    clip_dir = pjoin(raw_data_dir, object_type, video_id)  # <-- UPDATED
    if not os.path.isdir(clip_dir):
        print(f"[process_object] Missing clip dir: {clip_dir} -> skip")
        return files_counter, frames_counter, max_joints, object_cond
    
    # # ----------------------------
    # # GLB data
    # #  .../<clip_id>/sam3d/*.glb
    # # ----------------------------
    # # 1) Mesh from <clip_dir>/sam3d/<idx>.{obj|glb|gltf} (OBJ preferred)
    # mesh_src_path = _resolve_bestframe_mesh_path(clip_dir, frame_idx)

    # # Cache into:
    # # <dataset_dir>/<mesh_subdir>/[<category>/]<species>/<clip>/<frame_idx>.<ext>
    # clip_name = clip_dir.name  # e.g. "000_00"
    # if category and category != "__nocat__":
    #     mesh_local_dir = dataset_dir / mesh_subdir / category / species / clip_name
    # else:
    #     mesh_local_dir = dataset_dir / mesh_subdir / species / clip_name
    # mesh_local_dir.mkdir(parents=True, exist_ok=True)

    # mesh_local_path = mesh_local_dir / f"{frame_idx}{mesh_src_path.suffix.lower()}"

    # # Copy if missing or size differs (cheap change detector)
    # need_copy = (not mesh_local_path.exists()) or (mesh_local_path.stat().st_size != mesh_src_path.stat().st_size)
    # if need_copy:
    #     if mesh_src_path.suffix.lower() == ".obj":
    #         _copy_obj_with_mtl_and_textures(mesh_src_path, mesh_local_path)
    #     else:
    #         shutil.copy2(str(mesh_src_path), str(mesh_local_path))

    # # Load vertices/faces from SOURCE (or local; either is fine)
    # vertices_obj, faces = _load_mesh_vertices_faces(str(mesh_src_path))

    # ----------------------------
    # rig data (PER-CLIP)
    #   .../<clip_id>/inputs/rig.npz
    # ----------------------------
    rig_npz_path = pjoin(clip_dir, "inputs", "rig.npz")
    if not os.path.exists(rig_npz_path):
        print(f"[process_object] Missing rig.npz: {rig_npz_path} -> skip")
        return files_counter, frames_counter, max_joints, object_cond

    rig = np.load(rig_npz_path, allow_pickle=True)

    # Required keys for training cond
    required = ["vertices", "faces", "skinning_weights", "parents", "joints"]
    missing = [k for k in required if k not in rig.files]
    if missing:
        print(f"[process_object] rig.npz missing keys {missing} at {rig_npz_path} -> skip")
        return files_counter, frames_counter, max_joints, object_cond

    vertices = np.asarray(rig["vertices"], dtype=np.float32)
    faces = np.asarray(rig["faces"], dtype=np.int64)
    skinning_weights = np.asarray(rig["skinning_weights"], dtype=np.float32)
    parents = np.asarray(rig["parents"], dtype=np.int64).copy()
    joints = np.asarray(rig["joints"], dtype=np.float32)

    if parents.shape[0] > 0:
        parents[0] = -1

    object_cond["vertices"] = vertices
    object_cond["faces"] = faces
    object_cond["skinning_weights"] = skinning_weights
    object_cond["parents"] = parents
    object_cond["joint_names"] = list(rig["joint_names"]) if "joint_names" in rig.files else []
    if "joint_features" in rig.files:
        object_cond["joint_features"] = np.asarray(rig["joint_features"], dtype=np.float32)

    # rest joints -> root-relative
    object_cond["joints"] = convert_xyz_to_ric_np(joints)

    # topology
    joint_relations, joints_graph_dist = create_topology_edge_relations(
        object_cond["parents"], max_path_len=MAX_PATH_LEN
    )
    object_cond["joint_relations"] = joint_relations
    object_cond["joints_graph_dist"] = joints_graph_dist

    object_cond["object_type"] = species
    object_cond["video_id"] = video_id
    object_cond["category"] = cat
    object_cond["pose_optim_run"] = run_name

    kinematic_chains = parents2kinchains(object_cond["parents"], object_policy(species))
    object_cond["kinematic_chains"] = kinematic_chains

    # ----------------------------
    # motion (PER-CLIP)
    #   .../<clip_id>/optimized_joints.npy
    # ----------------------------
    joints_path = pjoin(clip_dir, "optimized_joints.npy")
    verts_opt_path = pjoin(clip_dir, "vertices_optim.npy")
    verts_target_path = pjoin(clip_dir, "vertices_target.npy")

    if not os.path.exists(joints_path):
        print(f"[process_object] Missing optimized_joints.npy: {joints_path} -> skip poses")
        # still provide cond (rig/topology)
        object_cond["mean"] = object_cond["joints"]
        object_cond["std"] = np.ones((object_cond["joints"].shape[-1],), dtype=np.float32)
        return files_counter, frames_counter, max_joints, object_cond

    print(f"processing clip: {object_type}/{video_id}")

    deformed_joints = np.load(joints_path)
    vertices_optim = np.load(verts_opt_path) if os.path.exists(verts_opt_path) else None
    vertices_target = np.load(verts_target_path) if os.path.exists(verts_target_path) else None

    deformed_joints_ric = convert_xyz_to_ric_np(deformed_joints)

    action = extract_action(video_id)

    out_name = f"{species}___{video_id}___{action}_{files_counter:05d}.npy"
    np.save(
        pjoin(dataset_dir, POSE_DIR, out_name),
        {
            "deformed_joints": deformed_joints_ric,
            "vertices_optim": vertices_optim,
            "vertices_target": vertices_target,
        },
    )

    # stats accumulation
    all_tensors = []
    if deformed_joints_ric.ndim == 2:
        all_tensors.append(deformed_joints_ric[None, :])
        files_counter += 1
        frames_counter += 1
        max_joints = max(max_joints, deformed_joints_ric.shape[0])
    else:
        all_tensors.append(deformed_joints_ric)
        files_counter += deformed_joints_ric.shape[0]
        frames_counter += deformed_joints_ric.shape[0]
        max_joints = max(max_joints, deformed_joints_ric.shape[1])

    all_tensors = np.concatenate(all_tensors, axis=0)
    _, std = get_mean_std(all_tensors)

    object_cond["mean"] = object_cond["joints"]
    object_cond["std"] = np.ones_like(std, dtype=np.float32) * np.mean(std)

    return files_counter, frames_counter, max_joints, object_cond


""" create dataset """
def create_data_samples(raw_data_dir=RAW_DATA_DIR, dataset_dir=DATASET_DIR):
    """
    UPDATED:
    - Reads <raw_data_dir>/removed_static_clips.txt (if exists)
    - Skips those clips during candidate discovery / processing

    Expected removed_static_clips.txt format:
      One clip path per line, relative to raw_data_dir, like:
        quadrupeds/Camel/pose_optim_actionmesh_31_anchor_sam3d/000_00
      (If your file has extra columns/tabs, we take the first token.)
    """
    os.makedirs(pjoin(dataset_dir, POSE_DIR), exist_ok=True)
    os.makedirs(pjoin(dataset_dir, VIS_DIR), exist_ok=True)

    files_counter = 0
    frames_counter = 0
    max_joints = 23

    objects_counter = dict()
    squared_positions_error = dict()
    cond = dict()

    CLIP_RE = re.compile(r"^\d+_\d+$")         # "000_00"
    POSE_OPT_RE = re.compile(r"^pose_optim_")  # "pose_optim_actionmesh_..."

    def list_immediate_dirs(root):
        try:
            return sorted(
                d for d in os.listdir(root)
                if os.path.isdir(pjoin(root, d))
            )
        except FileNotFoundError:
            return []

    # -----------------------------
    # NEW: load removed static clips
    # -----------------------------
    removed_static_path = pjoin(raw_data_dir, "removed_static_clips.txt")
    removed_set = set()
    if os.path.isfile(removed_static_path):
        with open(removed_static_path, "r") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                # take first token (supports tab-separated lines)
                s = s.split()[0]
                # normalize path separators and remove trailing slash
                s = s.replace("\\", os.sep).replace("/", os.sep).rstrip(os.sep)
                removed_set.add(s)

        print(f"[INFO] Loaded {len(removed_set)} removed static clips from: {removed_static_path}")
    else:
        print(f"[INFO] No removed_static_clips.txt found at: {removed_static_path} (not skipping any)")

    def is_removed_static(object_type_rel: str, clip_id: str) -> bool:
        """
        Match against entries like:
          <cat>/<species>/<run>/<clip>
        """
        rel = pjoin(object_type_rel, clip_id).replace("\\", os.sep).replace("/", os.sep).rstrip(os.sep)
        return rel in removed_set

    # Discover:
    # raw_data_dir/<cat>/<species>/pose_optim_*/<clip_id>/
    candidates = []
    cats = list_immediate_dirs(raw_data_dir)
    n_skipped = 0
    n_clips = 0
    n_species = 0
    for cat in cats:
        cat_dir = pjoin(raw_data_dir, cat)
        for species in list_immediate_dirs(cat_dir):
            sp_dir = pjoin(cat_dir, species)
            run_dirs = [d for d in list_immediate_dirs(sp_dir) if POSE_OPT_RE.match(d)]
            n_species += 1
            for run_name in run_dirs:
                run_dir = pjoin(sp_dir, run_name)
                clip_ids = [c for c in list_immediate_dirs(run_dir) if CLIP_RE.match(c)]
                for clip_id in clip_ids:
                    object_type_rel = pjoin(cat, species, run_name)

                    # NEW: skip if in removed_static_clips.txt
                    if is_removed_static(object_type_rel, clip_id):
                        # optional: comment out if too verbose
                        print(f"[SKIP static] {pjoin(object_type_rel, clip_id)}")
                        n_skipped += 1
                        continue

                    candidates.append((object_type_rel, clip_id))
                    n_clips += 1

    candidates = sorted(candidates)

    for object_type_rel, clip_id in candidates:
        parts = object_type_rel.split(os.sep)
        species = parts[-2]
        run = parts[-1]
        object_key = f"{species}___{clip_id}"

        cur_counter = files_counter
        try:
            files_counter, frames_counter, max_joints, object_cond = process_object(
                object_type=object_type_rel,
                video_id=clip_id,
                files_counter=files_counter,
                frames_counter=frames_counter,
                max_joints=max_joints,
                squared_positions_error=squared_positions_error,
                raw_data_dir=raw_data_dir,
                dataset_dir=dataset_dir,
            )
            cond[object_key] = object_cond
            objects_counter[object_key] = files_counter - cur_counter
        except Exception as err:
            print(err)
            print(f"failed to process: {object_key} (root: {object_type_rel})")
            continue

    # global std avg
    if len(cond) > 0:
        std_avg = 0.0
        for k in cond:
            std_avg += float(cond[k]["std"].mean())
        std_avg /= float(len(cond))
        for k in cond:
            cond[k]["std"] = np.ones_like(cond[k]["std"], dtype=np.float32) * std_avg

    print(
        "Total clips: %d, Frames: %d, Duration: %fm, Total species: %d, Skipped static clips: %d"
        % (files_counter, frames_counter, frames_counter / 12.5 / 60, n_species, n_skipped)
    )
    print("max joints: %d" % max_joints)

    with open(pjoin(dataset_dir, "metadata.txt"), "w") as text_file:
        text_file.write("max joints: %d\n" % max_joints)
        text_file.write("total frames: %d\n" % frames_counter)
        text_file.write("duration: %d\n" % (frames_counter / 12.5 / 60))
        text_file.write("~~~~ objects_counts - Total: %d ~~~~\n" % files_counter)
        text_file.write("~~~~ skipped static clips: %d ~~~~\n" % n_skipped)
        text_file.write("~~~~ total species: %d ~~~~\n" % n_species)
        for obj in objects_counter:
            text_file.write("%s: %d\n" % (obj, objects_counter[obj]))

    with open(pjoin(dataset_dir, "positions_error_rate.txt"), "w") as error_file:
        error_file.write("Position squared error per bvh file:\n")
        for f in squared_positions_error.keys():
            error_file.write("%s: %f\n" % (f, squared_positions_error[f]))

    np.save(pjoin(dataset_dir, "cond.npy"), cond)
    

###################################### TEST SET CREATION #################################################

def _clip_root(sp_dir: Path):
    """
    Return the directory that holds the clip folders of a species, or None.
    Supports <species>/sam3/<clip>/... and <species>/<clip>/... (clip folders are
    recognised by their riganything/ subfolder).
    """
    if (sp_dir / "sam3").is_dir():
        return sp_dir / "sam3"
    if any((c / "riganything").is_dir() for c in sp_dir.iterdir() if c.is_dir()):
        return sp_dir
    return None


def _discover_species_dirs(raw_root: Path):
    """
    Supports both:
      A) raw_root/<species>/[sam3/]<clip>/...
      B) raw_root/<category>/<species>/[sam3/]<clip>/...
    Returns list of tuples: (category, species_dir)
    """
    out = []

    # Case A: raw_root directly contains species dirs
    for p in sorted([x for x in raw_root.iterdir() if x.is_dir()]):
        if _clip_root(p) is not None:
            out.append(("__nocat__", p))

    if out:
        return out

    # Case B: raw_root contains categories, which contain species
    for cat_dir in sorted([x for x in raw_root.iterdir() if x.is_dir()]):
        for sp_dir in sorted([x for x in cat_dir.iterdir() if x.is_dir()]):
            if _clip_root(sp_dir) is not None:
                out.append((cat_dir.name, sp_dir))

    return out


def _load_training_std_scalar(train_dataset_dir: str, tol: float = 1e-6) -> float:
    """
    Load training std scalar from <train_dataset_dir>/cond.npy.

    Assumption (per your note): training std is the SAME scalar value for all entries.
    We'll read the first one and optionally warn if any differ by > tol.
    """
    train_cond_path = Path(train_dataset_dir) / "cond.npy"
    if not train_cond_path.is_file():
        raise SystemExit(f"[ERR] Training cond.npy not found: {train_cond_path}")

    train_cond = np.load(str(train_cond_path), allow_pickle=True).item()
    if not isinstance(train_cond, dict) or len(train_cond) == 0:
        raise SystemExit(f"[ERR] Training cond.npy is empty or not a dict: {train_cond_path}")

    train_std_scalar = None
    for _, v in train_cond.items():
        if isinstance(v, dict) and "std" in v:
            train_std_scalar = float(np.mean(np.asarray(v["std"])))
            break

    if train_std_scalar is None:
        raise SystemExit(f"[ERR] No 'std' found in training cond.npy: {train_cond_path}")

    # optional sanity check
    for k, v in train_cond.items():
        if isinstance(v, dict) and "std" in v:
            s = float(np.mean(np.asarray(v["std"])))
            if abs(s - train_std_scalar) > tol:
                print(f"[WARN] training std not constant: key={k} std={s} ref={train_std_scalar}")

    return train_std_scalar


from pathlib import Path
import numpy as np
import trimesh

def _load_mesh_vertices_faces(mesh_path: str):
    """
    Returns (V,3) float32 vertices and (F,3) int64 faces from a mesh.

    Key detail:
      - For OBJ, we use trimesh.load(..., process=False) to preserve the original
        'v' vertex list (no vertex splitting / welding).
      - For GLB/GLTF, we load as scene and concatenate geometries.
    """
    mesh_path = str(mesh_path)
    ext = Path(mesh_path).suffix.lower()

    if ext == ".obj":
        m = trimesh.load(mesh_path, process=False, maintain_order=True)

        # trimesh may return Scene if OBJ has multiple objects
        if isinstance(m, trimesh.Scene):
            geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise ValueError(f"No Trimesh geometry found in scene: {mesh_path}")
            mesh = trimesh.util.concatenate(geoms)
        elif isinstance(m, trimesh.Trimesh):
            mesh = m
        else:
            raise ValueError(f"Unsupported trimesh type for {mesh_path}: {type(m)}")

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)

        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"OBJ vertices invalid shape {vertices.shape} for {mesh_path}")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"OBJ faces invalid shape {faces.shape} for {mesh_path}")
        if faces.size > 0 and np.max(faces) >= vertices.shape[0]:
            raise ValueError(f"OBJ faces index out of bounds for {mesh_path}")

        return vertices, faces

    elif ext in {".glb", ".gltf"}:
        m = trimesh.load(mesh_path, force="scene")
        if isinstance(m, trimesh.Scene):
            geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise ValueError(f"No Trimesh geometry found in scene: {mesh_path}")
            mesh = trimesh.util.concatenate(geoms)
        elif isinstance(m, trimesh.Trimesh):
            mesh = m
        else:
            raise ValueError(f"Unsupported trimesh type for {mesh_path}: {type(m)}")

        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        return vertices, faces

    else:
        raise ValueError(f"Unsupported mesh extension: {ext} for {mesh_path}")


def _resolve_bestframe_mesh_path(clip_dir: Path, frame_idx: str) -> Path:
    """
    Prefer OBJ over GLB/GLTF for <clip_dir>/sam3d/<frame_idx>.

    Also accepts seeded frame tokens like "0000_seed2159" and resolves them
    to the underlying mesh frame "0000".

    Tries (in order):
      <frame_idx>.obj
      <frame_idx>.glb
      <frame_idx>.gltf
    """
    frame_token = str(frame_idx).strip()
    m = re.match(r"^(\d+)(?:_seed\d+)?$", frame_token)
    resolved_frame_idx = m.group(1) if m else frame_token

    sam3d_dir = clip_dir / "sam3d"
    if not sam3d_dir.is_dir():
        raise FileNotFoundError(f"Missing sam3d dir: {sam3d_dir}")

    for ext in (".obj", ".glb", ".gltf"):
        p = sam3d_dir / f"{resolved_frame_idx}{ext}"
        if p.is_file():
            print(f"[INFO] Found mesh for frame_idx={resolved_frame_idx}: {p}")
            return p

    raise FileNotFoundError(
        f"Missing mesh for frame_idx={resolved_frame_idx} under {sam3d_dir} (tried .obj, .glb, .gltf)"
    )


def _copy_obj_with_mtl_and_textures(obj_src: Path, obj_dst: Path):
    """
    Best-effort copy:
      - obj
      - sibling .mtl with same stem (if exists)
      - textures referenced by 'map_Kd' lines inside the mtl (if exist)

    Keeps relative paths inside cached folder so a downstream OBJ loader can still find them.
    Never raises (unless obj copy fails); texture copying failures are ignored.
    """
    obj_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(obj_src), str(obj_dst))

    mtl_src = obj_src.with_suffix(".mtl")
    if not mtl_src.is_file():
        return

    mtl_dst = obj_dst.with_suffix(".mtl")
    shutil.copy2(str(mtl_src), str(mtl_dst))

    # Copy map_Kd textures best-effort
    try:
        for line in mtl_src.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower().startswith("map_kd"):
                parts = s.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                tex_rel = parts[1].strip().strip('"')
                tex_src = (mtl_src.parent / tex_rel).resolve()
                if tex_src.is_file():
                    tex_dst = (mtl_dst.parent / tex_rel)
                    tex_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(tex_src), str(tex_dst))
    except Exception:
        pass


def process_object_testset(
    species: str,
    clip_dir: str,          # .../<species>/sam3/<clip>
    rig_dir: str,           # .../<clip>/riganything/<idx4>
    frame_idx: str,         # "0000" (string) used for obj/glb/npy/npz filenames
    files_counter: int,
    frames_counter: int,
    max_joints: int,
    test_dataset_dir: str,  # dataset dir where we store cached meshes/
    category: str = "__nocat__",          # used to build meshes layout
    mesh_subdir: str = "meshes",          # RENAMED: was glb_subdir
    store_rel_paths_in_cond: bool = True  # store mesh_path relative to test_dataset_dir
):
    clip_dir = Path(clip_dir)
    rig_dir = Path(rig_dir)
    test_dataset_dir = Path(test_dataset_dir)
    frame_token = str(frame_idx).strip()
    m = re.match(r"^(\d+)(?:_seed\d+)?$", frame_token)
    resolved_frame_idx = m.group(1) if m else frame_token

    # 1) Mesh from <clip_dir>/sam3d/<idx>.{obj|glb|gltf} (OBJ preferred)
    mesh_src_path = _resolve_bestframe_mesh_path(clip_dir, resolved_frame_idx)

    # Cache into:
    # <test_dataset_dir>/<mesh_subdir>/[<category>/]<species>/<clip>/<frame_idx>.<ext>
    clip_name = clip_dir.name  # e.g. "000_00"
    if category and category != "__nocat__":
        mesh_local_dir = test_dataset_dir / mesh_subdir / category / species / clip_name
    else:
        mesh_local_dir = test_dataset_dir / mesh_subdir / species / clip_name
    mesh_local_dir.mkdir(parents=True, exist_ok=True)

    mesh_local_path = mesh_local_dir / f"{resolved_frame_idx}{mesh_src_path.suffix.lower()}"

    # Copy if missing or size differs (cheap change detector)
    need_copy = (not mesh_local_path.exists()) or (mesh_local_path.stat().st_size != mesh_src_path.stat().st_size)
    if need_copy:
        if mesh_src_path.suffix.lower() == ".obj":
            _copy_obj_with_mtl_and_textures(mesh_src_path, mesh_local_path)
        else:
            shutil.copy2(str(mesh_src_path), str(mesh_local_path))

    # Load vertices/faces from SOURCE (or local; either is fine)
    vertices_obj, faces = _load_mesh_vertices_faces(str(mesh_src_path))

    # 2) Rig NPZ: <rig_dir>/<idx>.npz
    rig_npz_path = rig_dir / f"{resolved_frame_idx}.npz"
    if not rig_npz_path.is_file():
        raise FileNotFoundError(f"Missing rig npz: {rig_npz_path}")

    rig = np.load(str(rig_npz_path), allow_pickle=True)
    joints = np.asarray(rig["joints"], dtype=np.float32)
    parents = np.asarray(rig["parents"], dtype=np.int64).copy()
    skinning_weights = np.asarray(rig["skinning_weights"], dtype=np.float32)
    joint_names = list(rig["joint_names"]) if "joint_names" in rig.files else []

    if parents.shape[0] > 0:
        parents[0] = -1
        
    # if joints.shape[0] > MAX_JOINTS:
    #     raise ValueError(
    #         f"Too many joints in rig npz: {rig_npz_path} has {joints.shape[0]} > MAX_JOINTS={MAX_JOINTS}"
    #     )

    # Use rig["pointcloud"] as vertices
    vertices = np.asarray(rig["pointcloud"], dtype=np.float32)
    if skinning_weights.ndim == 2 and vertices.shape[0] != skinning_weights.shape[0]:
        raise ValueError(
            f"Vertex count mismatch: rig pointcloud V={vertices.shape[0]} weights rows={skinning_weights.shape[0]}"
        )
        
    if vertices.shape[0] != faces.max() + 1:
        raise ValueError(
            f"Vertex count mismatch: rig pointcloud V={vertices.shape[0]} faces max index={faces.max()}"
        )

    # 3) Joint features (REQUIRED):
    joint_features = None
    if "joint_features" in rig.files:
        jf = np.asarray(rig["joint_features"], dtype=np.float32)
        if jf.ndim == 2 and jf.shape[0] == joints.shape[0]:
            joint_features = jf
        else:
            print(
                f"[WARN] joint_features in NPZ shape mismatch at {rig_npz_path}: "
                f"got {jf.shape}, expected (J,D) with J={joints.shape[0]}"
            )
    else:
        jf_path = rig_dir / "joint_features.npy"
        if jf_path.is_file():
            jf = np.asarray(np.load(str(jf_path)), dtype=np.float32)
            if jf.ndim == 2 and jf.shape[0] == joints.shape[0]:
                joint_features = jf
            else:
                print(
                    f"[WARN] joint_features.npy shape mismatch at {jf_path}: "
                    f"got {jf.shape}, expected (J,D) with J={joints.shape[0]}"
                )
        else:
            print(f"[WARN] No joint_features found in rig NPZ or joint_features.npy at {rig_dir}")

    # 4) Vertex features (optional)
    vertex_features = None
    vf_path = clip_dir / "sam3d_vertex_features" / f"{resolved_frame_idx}.npy"
    if vf_path.is_file():
        vertex_features = np.asarray(np.load(str(vf_path)), dtype=np.float32)
        
    object_cond = dict()
    object_cond["vertices"] = vertices
    object_cond["faces"] = faces
    object_cond["skinning_weights"] = skinning_weights
    object_cond["parents"] = parents
    object_cond["joint_names"] = joint_names
    object_cond["joint_features"] = joint_features
    object_cond["vertex_features"] = vertex_features  # optional extra

    # store local mesh path in cond
    if store_rel_paths_in_cond:
        object_cond["mesh_path"] = str(mesh_local_path.relative_to(test_dataset_dir))
    else:
        object_cond["mesh_path"] = str(mesh_local_path)

    # optional: keep source path for debugging
    object_cond["mesh_path_src"] = str(mesh_src_path)

    object_cond["rig_path"] = str(rig_npz_path)

    assert object_cond["joint_features"] is not None, (
        "[assert] joint features are required for testset processing. "
        "Expected NPZ key 'joint_features' or rig_dir/joint_features.npy"
    )

    object_cond["joints"] = convert_xyz_to_ric_np(joints)

    joint_relations, joints_graph_dist = create_topology_edge_relations(
        object_cond["parents"], max_path_len=MAX_PATH_LEN
    )
    object_cond["joint_relations"] = joint_relations
    object_cond["joints_graph_dist"] = joints_graph_dist
    object_cond["object_type"] = species

    try:
        pol = object_policy(species)
    except Exception:
        pol = None
    object_cond["kinematic_chains"] = parents2kinchains(object_cond["parents"], pol)

    object_cond["mean"] = object_cond["joints"]
    object_cond["std"] = np.ones_like(object_cond["joints"], dtype=np.float32) * 0.02333  # placeholder

    files_counter += 1
    frames_counter += 1
    max_joints = max(max_joints, int(parents.shape[0]))

    return files_counter, frames_counter, max_joints, object_cond


def create_test_data_samples(
    test_raw_data_dir=TEST_RAW_DATA_DIR,
    test_dataset_dir=TEST_DATASET_DIR,
    train_dataset_dir=None,
    mesh_subdir: str = "meshes",          # RENAMED: was glb_subdir
    store_rel_paths_in_cond: bool = True, # store mesh_path relative to test_dataset_dir
):
    """
    Create processed tensors for test set samples, with CLI-overridable dirs.

    Expected layouts:
      (Preferred) test_raw_data_dir/<cat>/<species>/[sam3/]<clip>/...
      (Also ok)   test_raw_data_dir/<species>/[sam3/]<clip>/...

    std is set to the training dataset std scalar from <train_dataset_dir>/cond.npy

    Copies meshes (OBJ preferred over GLB/GLTF) into:
      <test_dataset_dir>/<mesh_subdir>/[<cat>/]<species>/<clip>/<frame_idx>.<ext>
    and stores that local path in cond[k]["mesh_path"].
    """
    os.makedirs(pjoin(test_dataset_dir, POSE_DIR), exist_ok=True)
    os.makedirs(pjoin(test_dataset_dir, VIS_DIR), exist_ok=True)
    os.makedirs(pjoin(test_dataset_dir, mesh_subdir), exist_ok=True)

    raw_root = Path(test_raw_data_dir)
    if not raw_root.is_dir():
        raise SystemExit(f"[ERR] TEST_RAW_DATA_DIR not found: {raw_root}")

    species_entries = _discover_species_dirs(raw_root)
    if not species_entries:
        raise SystemExit(
            f"[ERR] No species dirs found under: {raw_root} "
            f"(expected .../<species>/[sam3/]<clip> or .../<cat>/<species>/[sam3/]<clip>)"
        )

    if train_dataset_dir is None:
        raise SystemExit("[ERR] train_dataset_dir is None. Please pass train_dataset_dir=<...> or use the CLI flag.")

    train_std_scalar = _load_training_std_scalar(train_dataset_dir)

    files_counter = 0
    frames_counter = 0
    max_joints = 0

    objects_counter = dict()
    cond = dict()

    for category, sp_dir in species_entries:
        species = sp_dir.name
        sam3_root = _clip_root(sp_dir)
        if sam3_root is None:
            print(f"[SKIP] no clip dirs under species: {category}/{species}")
            continue

        clip_dirs = sorted([p for p in sam3_root.iterdir() if p.is_dir() and (p / "riganything").is_dir()])
        if not clip_dirs:
            print(f"[SKIP] no clip dirs under: {sam3_root}")
            continue

        counter_key = f"{category}/{species}" if category != "__nocat__" else species
        objects_counter.setdefault(counter_key, 0)

        for clip_dir in clip_dirs:
            clip = clip_dir.name

            rig_root = clip_dir / "riganything"
            if not rig_root.is_dir():
                print(f"[SKIP] no riganything/ for {category}/{species}/{clip}")
                continue

            rig_idx_dirs = sorted([p for p in rig_root.iterdir() if p.is_dir()])
            if not rig_idx_dirs:
                print(f"[SKIP] no idx folders under {rig_root} (expected 0000/ etc)")
                continue

            for rig_dir in rig_idx_dirs:
                frame_idx = rig_dir.name  # e.g. "0000"
                sample_key = f"{species}___{clip}___{frame_idx}"

                try:
                    files_counter, frames_counter, max_joints, object_cond = process_object_testset(
                        species=species,
                        clip_dir=str(clip_dir),
                        rig_dir=str(rig_dir),
                        frame_idx=frame_idx,
                        files_counter=files_counter,
                        frames_counter=frames_counter,
                        max_joints=max_joints,
                        test_dataset_dir=str(test_dataset_dir),
                        category=category,
                        mesh_subdir=mesh_subdir,  # RENAMED
                        store_rel_paths_in_cond=store_rel_paths_in_cond,
                    )
                    cond[sample_key] = object_cond
                    objects_counter[counter_key] += 1
                except Exception as err:
                    print(err)
                    print(f"[FAIL] {sample_key}")
                    continue

    if len(cond) == 0:
        raise SystemExit("[ERR] No valid samples found; cond is empty.")

    # Set ALL test std to training std scalar
    for k in cond:
        cond[k]["std"] = np.ones_like(cond[k]["std"], dtype=np.float32) * train_std_scalar

    print(
        "Total clips: %d, Frames: %d, Duration: %fm"
        % (files_counter, frames_counter, frames_counter / 12.5 / 60)
    )
    print("max joints: %d" % (max_joints))
    print("train std scalar: %g" % (train_std_scalar))

    with open(pjoin(test_dataset_dir, "metadata.txt"), "w") as text_file:
        text_file.write("max joints: %d\n" % (max_joints))
        text_file.write("total frames: %d\n" % (frames_counter))
        text_file.write("duration: %d\n" % (frames_counter / 12.5 / 60))
        text_file.write("train_std_scalar: %g\n" % (train_std_scalar))
        text_file.write("~~~~ objects_counts - Total: %d ~~~~\n" % (files_counter))
        for sp in sorted(objects_counter.keys()):
            text_file.write("%s: %d\n" % (sp, objects_counter[sp]))

    np.save(pjoin(test_dataset_dir, "cond.npy"), cond)
    
##################################################################

############ Recover animation from motion features ##############
def recover_root_quat_and_pos_np(data):
    # root_feature_vector.shape = (frames, angular_vel || linear_xz_vel || root_height || zero pad)
    r_rot_quat = Quaternions.from_transforms(rotation_6d_to_matrix_np(data[:, 3:9]))

    r_pos = np.zeros(data.shape[:-1] + (3,))
    r_pos[..., 1:, [0, 2]] = data[..., :-1, [9, 11]]
    '''Add Y-axis rotation to root position'''
    r_pos = -r_rot_quat * r_pos

    r_pos = np.cumsum(r_pos, axis = -2)
    r_pos[...,1] = data[..., 1]
    return r_rot_quat, r_pos

""" recover quaternions and positions from features for torch tensors """
def recover_root_quat_and_pos(data: torch.Tensor):
    """
    Recover root quaternion and position from motion features.
    Args:
        data: (T, 13) or (B, T, 13) tensor
              13D feature per frame: [ang_vel_y, lin_vel_x, lin_vel_z, height_y, ...]
    Returns:
        r_rot_quat: (T, 4) or (B, T, 4) quaternion (w, x, y, z)
        r_pos: (T, 3) or (B, T, 3) absolute root position
    """
    is_batched = data.dim() == 3
    if not is_batched:
        data = data.unsqueeze(0)  # add batch dim → (1, T, 13)

    B, T, _ = data.shape

    # === Step 1: integrate angular velocity to get cumulative rotation ===
    rot_vel = data[:, :, 0]                     # (B, T)
    r_rot_ang = torch.zeros_like(rot_vel)      # (B, T)
    r_rot_ang[:, 1:] = rot_vel[:, :-1]
    r_rot_ang = torch.cumsum(r_rot_ang, dim=1) # (B, T)

    # === Step 2: build Y-axis quaternions ===
    cos_half = torch.cos(r_rot_ang / 2)
    sin_half = torch.sin(r_rot_ang / 2)
    zeros = torch.zeros_like(cos_half)
    r_rot_quat = torch.stack([cos_half, zeros, sin_half, zeros], dim=-1)  # (B, T, 4)

    # === Step 3: recover root velocity in local frame ===
    r_vel = torch.zeros(B, T, 3, dtype=data.dtype, device=data.device)
    r_vel[:, 1:, 0] = data[:, :-1, 1]  # lin_vel_x
    r_vel[:, 1:, 2] = data[:, :-1, 2]  # lin_vel_z

    # Apply inverse rotation
    r_pos = -rotate_vector_by_quaternion(r_vel, r_rot_quat)  # (B, T, 3)

    # === Step 4: integrate position and inject height ===
    r_pos = torch.cumsum(r_pos, dim=1)
    r_pos[:, :, 1] = data[:, :, 3]  # height_y

    if not is_batched:
        return r_rot_quat[0], r_pos[0]
    return r_rot_quat, r_pos


def rotate_vector_by_quaternion(v: torch.Tensor, q: torch.Tensor):
    """
    Rotate vector v by quaternion q. Supports both batched and non-batched input.
    Args:
        v: (..., 3) vector(s)
        q: (..., 4) quaternion(s) in (w, x, y, z)
    Returns:
        rotated: (..., 3) rotated vector(s)
    """
    def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        """Quaternion multiplication for (..., 4) shape"""
        w1, x1, y1, z1 = q1.unbind(-1)
        w2, x2, y2, z2 = q2.unbind(-1)

        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        return torch.stack([w, x, y, z], dim=-1)

    orig_shape = v.shape

    # Reshape to (..., 3), (..., 4)
    v = v.reshape(-1, 3)
    q = q.reshape(-1, 4)

    # Convert vector to quaternion (0, v)
    v_quat = torch.zeros(q.shape[0], 4, device=v.device, dtype=v.dtype)
    v_quat[:, 1:] = v

    # Compute q * v * q^-1
    temp = quat_mul(q, v_quat)
    q_inv = q.clone()
    q_inv[:, 1:] *= -1
    rotated = quat_mul(temp, q_inv)[:, 1:]

    # Restore original batch shape
    return rotated.view(*orig_shape)


""" recover xyz positions from ric (root relative positions) numpy """
def recover_from_bvh_ric_np(data):
    # print("motion shape: ", data.shape)
    r_rot_quat, r_pos = recover_root_quat_and_pos_np(data[..., 0, :])
    positions = data[..., 1:, :3]
    positions = np.repeat(-r_rot_quat[..., None, :], positions.shape[-2], axis=-2) * positions
    '''Add root XZ to joints'''
    positions[..., 0] += r_pos[..., 0:1]
    positions[..., 2] += r_pos[..., 2:3]
    '''Concate root and joints'''
    positions = np.concatenate([r_pos[..., np.newaxis, :], positions], axis=-2)
    return positions

""" recover xyz positions from rot (root relative positions) numpy """
def recover_from_bvh_rot_np(data, parents, offsets):
    r_rot_quat, r_pos = recover_root_quat_and_pos_np(data[:,0])
    r_rot_cont6d = get_6d_rep(r_rot_quat)
    start_indx = 3
    end_indx = 9
    cont6d_params = data[..., 1:, start_indx:end_indx]
    cont6d_params = np.concatenate([r_rot_cont6d[:, None, :], cont6d_params], axis=-2)
    cont6d_params_hml_order = rotation_6d_to_matrix_np(cont6d_params)
    cont6d_params = np.eye(3)[None, None].repeat(cont6d_params.shape[0], axis=0).repeat(cont6d_params.shape[1], axis=1)
    for j, p in enumerate(parents[1:], 1):
        cont6d_params[:, p] = cont6d_params_hml_order[:, j]
    rotations = Quaternions.from_transforms(cont6d_params)
    rotations[:, 0] = -r_rot_quat * rotations[:, 0]
    positions = offsets[None].repeat(data.shape[0], axis=0)
    positions[:, 0] = r_pos
    anim = Animation(rotations=rotations, positions=positions, parents=parents, offsets=offsets, orients=Quaternions.id(0))
    
    return positions_global(anim), anim


""" recover xyz positions from ric (root relative positions) torch """
def recover_from_bvh_ric_torch(data):
    """
    Recover global joint positions from root-relative motion features.

    Args:
        data: (T, J, D) or (B, T, J, D) tensor
            - data[..., 0, :] is root motion feature (13D):
              [ang_vel_y, lin_vel_x, lin_vel_z, height_y, ..., 6D rotation, 3D linear vel, foot contact]
            - data[..., 1:, :3] is root-relative joint position (XYZ)

    Returns:
        positions: (..., J, 3) tensor of global joint positions
    """
    # print("Recovering from RIC data with shape:", data.shape)
    # Recover root quaternion (w, x, y, z) and root position (x, y, z)
    r_quat, r_pos = recover_root_quat_and_pos(data[..., 0, :])  # (..., 4), (..., 3)

    # Get root-relative joint positions (excluding root)
    rel_pos = data[..., 1:, :3]  # (..., J-1, 3)

    # Apply inverse rotation to relative joints
    # rotate_vector_by_quaternion assumes input is (T, 3) and q is (T, 4), so we need to flatten + reshape
    orig_shape = rel_pos.shape
    rel_pos_flat = rel_pos.reshape(-1, 3)
    r_quat_flat = r_quat.unsqueeze(-2).expand(*rel_pos.shape[:-1], 4).reshape(-1, 4)

    rotated = rotate_vector_by_quaternion(rel_pos_flat, r_quat_flat)
    rotated = rotated.reshape(*orig_shape)  # (..., J-1, 3)

    # Add root XZ position
    rotated[..., 0] += r_pos[..., 0].unsqueeze(-1)  # X
    rotated[..., 2] += r_pos[..., 2].unsqueeze(-1)  # Z

    # Concatenate root position
    full_pos = torch.cat([r_pos.unsqueeze(-2), rotated], dim=-2)  # (..., J, 3)

    return full_pos


""" recover xyz positions from ric (root relative positions) torch """
def convert_ric_to_xyz_torch(data):
    """
    Recover global joint positions from root-relative motion features.

    Args:
        data: (T, J, D) or (B, T, J, D) tensor
            - data[..., 0, :] is root motion feature (13D):
              [ang_vel_y, lin_vel_x, lin_vel_z, height_y, ..., 6D rotation, 3D linear vel, foot contact]
            - data[..., 1:, :3] is root-relative joint position (XYZ)

    Returns:
        positions: (..., J, 3) tensor of global joint positions
    """
    # Root position (x, y, z)
    r_pos = data[..., 0, :3]          # (T, 3) or (B, T, 3)
    rel_pos = data[..., 1:, :3]       # (T, J-1, 3) or (B, T, J-1, 3)

    # Broadcast root position across all joints
    rel_pos = rel_pos + r_pos.unsqueeze(-2)  # (T, 1, 3) or (B, T, 1, 3)

    # Add root back at joint index 0
    full_pos = torch.cat([r_pos.unsqueeze(-2), rel_pos], dim=-2)  # (..., J, 3)
    return full_pos


def convert_ric_to_xyz_np(data):
    """
    Recover global joint positions from root-relative motion features (NumPy version).

    Args:
        data: np.ndarray of shape (..., J, D)
            - data[..., 0, :3] is the root position (x, y, z)
            - data[..., 1:, :3] are root-relative joint positions (XYZ)

    Returns:
        full_pos: np.ndarray of shape (..., J, 3)
            Global joint positions.
    """
    data = np.asarray(data)

    # Root global position (..., 3)
    r_pos = data[..., 0, :3]

    # Root-relative joint positions (..., J-1, 3)
    rel_pos = data[..., 1:, :3]

    # Recover absolute joint positions
    global_pos = rel_pos + r_pos[..., np.newaxis, :]  # (..., J-1, 3)

    # Concatenate root back at front
    full_pos = np.concatenate([r_pos[..., np.newaxis, :], global_pos], axis=-2)

    return full_pos


def convert_xyz_to_ric_torch(positions):
    """
    Convert global joint positions to RIC (root-relative joint coordinates).

    Args:
        positions: torch.Tensor of shape (..., J, 3)
            Global 3D joint positions. The first joint (index 0) is the root.

    Returns:
        ric: torch.Tensor of shape (..., J, 3)
            Root-relative joint positions, where:
                ric[..., 0, :] = root position (unchanged)
                ric[..., 1:, :] = joint_positions - root_position
    """
    # Root global position (..., 3)
    root_pos = positions[..., 0, :]  # (..., 3)

    # Root-relative positions for other joints
    rel_pos = positions[..., 1:, :] - root_pos.unsqueeze(-2)  # (..., J-1, 3)

    # Keep root position as-is (optional: could be set to zeros if desired)
    ric = torch.cat([root_pos.unsqueeze(-2), rel_pos], dim=-2)

    return ric


def convert_xyz_to_ric_np(positions):
    """
    Convert global joint positions to RIC (root-relative joint coordinates) — NumPy version.

    Args:
        positions: np.ndarray of shape (..., J, 3)
            Global 3D joint positions. The first joint (index 0) is the root.

    Returns:
        ric: np.ndarray of shape (..., J, 3)
            Root-relative coordinates where:
                ric[..., 0, :] = root global position
                ric[..., 1:, :] = joint_positions - root_position
    """
    positions = np.asarray(positions)
    root_pos = positions[..., 0, :]  # (..., 3)
    rel_pos = positions[..., 1:, :] - root_pos[..., np.newaxis, :]  # (..., J-1, 3)
    ric = np.concatenate([root_pos[..., np.newaxis, :], rel_pos], axis=-2)
    return ric

################################################################

################ Parents to kinematic chains ###################
def reverse_insort(a, x, lo=0, hi=None):
    """Insert item x in list a, and keep it reverse-sorted assuming a
    is reverse-sorted.

    If x is already in a, insert it to the right of the rightmost x.

    Optional args lo (default 0) and hi (default len(a)) bound the
    slice of a to be searched.
    """
    if lo < 0:
        raise ValueError('lo must be non-negative')
    if hi is None:
        hi = len(a)
    while lo < hi:
        mid = (lo+hi)//2
        if x > a[mid]: hi = mid
        else: lo = mid+1
    a.insert(lo, x)

def parents2kinchains(parents, policy = 'h_first'):
    chains = list()
    children_dict = {i:[] for i in range(len(parents))}
    for j,p in enumerate(parents[1: ], start=1):
        if policy == 'h_first':
            reverse_insort(children_dict[p], j)
        else:
            bisect.insort(children_dict[p], j)
    recursion_kinchains([], 0, children_dict, chains, policy)
    return chains

def recursion_kinchains(chain, j, children_dict, chains, policy):
    children = children_dict[j]
    if len(children) == 0: #ee
        chain.append(j)
        chains.append(chain) 
    elif len(children) == 1:
        chain.append(j)
        recursion_kinchains(chain, children[0], children_dict, chains, policy)
    else:
        chain.append(j)
        if policy == 'h_first':
            main_child = max(children)
        else:
            main_child = min(children)
        for child in children:
            if child == main_child:
                recursion_kinchains(chain, child, children_dict, chains, policy)
            else:
                recursion_kinchains([j], child, children_dict, chains, policy)  
      
################################################################

####################### Augmentations ##########################
def _nearest_surviving_ancestor_old_index(j, parents_old, removed_set):
    """
    Return an ancestor (old indexing) that is NOT removed.
    If the whole chain is removed (shouldn't happen if root kept), fall back to 0.
    """
    cur = j
    while cur in removed_set:
        p = parents_old[cur]
        if p < 0:  # hit root sentinel
            return 0
        cur = p
    return cur

def _remap_after_removal(n_old, remove_joints):
    """
    Build old->new index map for joints after deleting remove_joints.
    Removed joints map to -1.
    """
    removed_set = set(remove_joints)
    old_to_new = -np.ones((n_old,), dtype=np.int64)
    new_i = 0
    for old_i in range(n_old):
        if old_i in removed_set:
            continue
        old_to_new[old_i] = new_i
        new_i += 1
    keep_indices = [i for i in range(n_old) if i not in removed_set]
    return old_to_new, keep_indices

def _redistribute_and_delete_skinning_weights(skinning_weights, parents_old, remove_joints, root_index_old=0):
    """
    skinning_weights: (V, J_old)
    - Move weight mass from removed joints to nearest surviving ancestor
    - Delete removed columns
    - Renormalize rows (fallback root=1 if row sum is 0)
    """
    if skinning_weights is None:
        return None

    V, J_old = skinning_weights.shape
    remove_joints = sorted(set(remove_joints), reverse=True)
    removed_set = set(remove_joints)

    # If nothing removed, keep as-is
    if len(remove_joints) == 0:
        return skinning_weights

    # Build old->new mapping for kept joints
    old_to_new, keep_indices = _remap_after_removal(J_old, remove_joints)

    # Accumulate into kept-joint space directly
    w_new = np.zeros((V, len(keep_indices)), dtype=skinning_weights.dtype)

    # First copy kept joints
    w_new[:, :] = skinning_weights[:, keep_indices]

    # Reassign removed joints to nearest surviving ancestor
    for rj in remove_joints:
        target_old = _nearest_surviving_ancestor_old_index(rj, parents_old, removed_set)
        if target_old < 0:
            target_old = root_index_old
        target_new = old_to_new[target_old]
        if target_new < 0:
            # if ancestor also removed (should be rare due to nearest logic), fallback to new-root (0)
            target_new = 0
        w_new[:, target_new] += skinning_weights[:, rj]

    # Renormalize rows
    row_sum = w_new.sum(axis=1, keepdims=True)
    zero_mask = (row_sum[:, 0] <= 1e-12)
    if np.any(zero_mask):
        # fallback: root weight = 1
        w_new[zero_mask, :] = 0
        w_new[zero_mask, 0] = 1
        row_sum = w_new.sum(axis=1, keepdims=True)

    w_new = w_new / row_sum
    return w_new

def _insert_joint_split_skinning_weights(skinning_weights, add_j, split=0.5):
    """
    Insert a new joint at index add_j (before old add_j).
    The old add_j becomes add_j+1. Split its weights:
      w_new_joint = w_old * split
      w_old_joint_shifted = w_old * (1 - split)
    """
    if skinning_weights is None:
        return None

    assert 0.0 <= split <= 1.0
    V, J = skinning_weights.shape
    w = skinning_weights

    w_old = w[:, add_j].copy()
    w_new_joint = w_old * split
    w_old_shifted = w_old * (1.0 - split)

    # Build augmented weights (V, J+1)
    w_aug = np.concatenate(
        [
            w[:, :add_j],
            w_new_joint[:, None],
            w_old_shifted[:, None],
            w[:, add_j+1:],
        ],
        axis=1,
    )
    # Row sums should already match original (numerically stable), but keep it safe:
    row_sum = w_aug.sum(axis=1, keepdims=True)
    zero_mask = (row_sum[:, 0] <= 1e-12)
    if np.any(zero_mask):
        w_aug[zero_mask, :] = 0
        w_aug[zero_mask, 0] = 1
        row_sum = w_aug.sum(axis=1, keepdims=True)
    w_aug = w_aug / row_sum
    return w_aug


####################### Augmentations ##########################
def remove_joints_augmentation(data, removal_rate, mean, std):
    motion = data['motion']
    m_length = data['length']
    object_type = data['object_type']
    parents = data['parents']
    joints_graph_dist = data['joints_graph_dist']
    joints_relations = data['joints_relations']
    tpos_first_frame = data['tpos_first_frame']
    joints_names_embs = data['joints_names_embs']
    kinematic_chains = data['kinematic_chains']
    vertices = data['vertices']
    faces = data['faces']
    skinning_weights = data['skinning_weights']
    vertices_target = data['vertices_target']
    vertex_area_weights = data['vertex_area_weights']

    # --- choose joints to remove (your existing logic) ---
    ee = [chain[-1] for chain in kinematic_chains]
    possible_feet = np.unique(np.where(motion[..., -1] > 0)[1])
    if object_type in ['KingCobra', 'Anaconda']:
        possible_feet = []
    removal_options = [j for j in ee if j not in possible_feet]

    remove_joints = sorted(
        random.sample(removal_options, math.floor(len(removal_options) * removal_rate)),
        reverse=True
    )

    # Save old parents for weight redistribution (IMPORTANT)
    parents_old = parents.copy()

    # --- motion/topology tensors ---
    motion = np.delete(motion, remove_joints, axis=1)

    new_ee = [parents_old[j] for j in remove_joints if np.count_nonzero(parents_old == parents_old[j]) == 1]
    for el in new_ee:
        if 0 <= el < joints_relations.shape[0]:
            joints_relations[el, el] = 5

    parents = np.delete(parents, remove_joints, axis=0)
    joints_relations = np.delete(np.delete(joints_relations, remove_joints, axis=0), remove_joints, axis=1)

    # adjust parent indices after deletion
    for rj in remove_joints:
        parents[parents > rj] -= 1

    joints_graph_dist = np.delete(np.delete(joints_graph_dist, remove_joints, axis=0), remove_joints, axis=1)
    tpos_first_frame = np.delete(tpos_first_frame, remove_joints, axis=0)
    joints_names_embs = np.delete(joints_names_embs, remove_joints, axis=0)
    mean = np.delete(mean, remove_joints, axis=0)
    std = np.delete(std, remove_joints, axis=0)

    # --- NEW: skinning weights update ---
    skinning_weights = _redistribute_and_delete_skinning_weights(
        skinning_weights=skinning_weights,
        parents_old=parents_old,
        remove_joints=remove_joints,
        root_index_old=0,
    )

    object_type = f'{object_type}__remove{remove_joints}'
    return (motion, m_length, object_type, parents, joints_graph_dist, joints_relations,
            tpos_first_frame, joints_names_embs, kinematic_chains, vertices, faces,
            skinning_weights, vertices_target, vertex_area_weights, mean, std)


def add_joint_augmentation(data, mean, std, split_skinning=0.5):
    motion = data['motion']
    m_length = data['length']
    object_type = data['object_type']
    parents = data['parents']
    joints_graph_dist = data['joints_graph_dist']
    joints_relations = data['joints_relations']
    tpos_first_frame = data['tpos_first_frame']
    joints_names_embs = data['joints_names_embs']
    kinematic_chains = data['kinematic_chains']
    vertices = data['vertices']
    faces = data['faces']
    skinning_weights = data['skinning_weights']
    vertices_target = data['vertices_target']
    vertex_area_weights = data['vertex_area_weights']

    n_joints = motion.shape[1]

    # your constraint: has exactly 1 child, parent not root, not root
    possible_joints_to_add = [
        j for j in range(1, n_joints)
        if np.count_nonzero(joints_relations[j] == 2) == 1 and joints_relations[j, 0] != 1
    ]
    if len(possible_joints_to_add) == 0:
        return (motion, m_length, object_type, parents, joints_graph_dist, joints_relations,
                tpos_first_frame, joints_names_embs, kinematic_chains, vertices, faces,
                skinning_weights, vertices_target, vertex_area_weights, mean, std)

    add_j = random.choice(possible_joints_to_add)

    # motion features
    j_feats = motion[:, add_j].copy()
    p_feats = motion[:, parents[add_j]]
    new_feats = ((j_feats + p_feats) / 2).copy()

    # tpos features
    tpos_j_feats = tpos_first_frame[add_j].copy()
    tpos_p_feats = tpos_first_frame[parents[add_j]]
    tpos_new_feats = ((tpos_j_feats + tpos_p_feats) / 2)

    # mean/std
    mean_j_feats = mean[add_j].copy()
    mean_p_feats = mean[parents[add_j]]
    mean_new_feats = ((mean_j_feats + mean_p_feats) / 2).copy()

    std_j_feats = std[add_j].copy()
    std_new_feats = std_j_feats.copy()

    # name embeddings
    emb_j_feats = joints_names_embs[add_j]
    emb_p_feats = joints_names_embs[parents[add_j]]
    emb_new_feats = (emb_j_feats + emb_p_feats) / 2

    # apply augmentation (insert new joint at add_j, shift old add_j -> add_j+1)
    augmented = np.concatenate(
        [motion[:, :add_j], new_feats[:, None], j_feats[:, None], motion[:, add_j+1:]],
        axis=1
    ).copy()

    tpos_first_frame_augmented = np.vstack(
        [tpos_first_frame[:add_j], tpos_new_feats[None], tpos_j_feats[None], tpos_first_frame[add_j+1:]]
    ).copy()

    mean_augmented = np.vstack(
        [mean[:add_j], mean_new_feats[None], mean_j_feats[None], mean[add_j+1:]]
    ).copy()

    std_augmented = np.vstack(
        [std[:add_j], std_new_feats[None], std_j_feats[None], std[add_j+1:]]
    ).copy()

    joints_names_embs_augmented = np.vstack(
        [joints_names_embs[:add_j], emb_new_feats[None], joints_names_embs[add_j:]]
    ).copy()

    # parents: new joint's parent is old parent(add_j); old add_j's parent becomes new joint
    augmented_parents = parents.copy()
    augmented_parents[augmented_parents >= add_j] += 1
    augmented_parents = augmented_parents.tolist()
    augmented_parents = np.array(augmented_parents[:add_j] + [parents[add_j] if parents[add_j] < add_j else parents[add_j] + 1] + augmented_parents[add_j:])

    # Make shifted old add_j (now at add_j+1) parent = add_j (new joint)
    augmented_parents[add_j + 1] = add_j

    # topology conditions (your existing function)
    relations, graph_dist = create_topology_edge_relations(augmented_parents.tolist(), max_path_len=MAX_PATH_LEN)

    # --- NEW: skinning weights update ---
    skinning_weights_augmented = _insert_joint_split_skinning_weights(
        skinning_weights=skinning_weights,
        add_j=add_j,
        split=split_skinning
    )

    object_type = f'{object_type}__add{add_j}'
    return (augmented, m_length, object_type, augmented_parents, graph_dist, relations,
            tpos_first_frame_augmented, joints_names_embs_augmented, kinematic_chains,
            vertices, faces, skinning_weights_augmented, vertices_target, vertex_area_weights,
            mean_augmented, std_augmented)
################################################################