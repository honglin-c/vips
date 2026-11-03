import torch
from torch.utils import data
from torch.utils.data.sampler import WeightedRandomSampler
import numpy as np
import os
from os.path import join as pjoin
import random
from torch.utils.data._utils.collate import default_collate
from data_loaders.truebones.truebones_utils.get_opt import get_opt
from data_loaders.truebones.truebones_utils.motion_process import remove_joints_augmentation, add_joint_augmentation
from model.conditioners import T5Conditioner

# For single-frame (pose) batches, we don't need to sort by sequence length.
def collate_fn(batch):
    return default_collate(batch)


""" extract parents based on first frame """
def get_motion_parents(motion):
    joints_num = motion.shape[1]
    parents_map = np.sum(motion[0]**2, axis=2)
    parents = [-1]
    for j in range(1, joints_num):
        j_parent = np.where(parents_map[j] != 0)[0][0]
        parents.append(j_parent)
    return parents


""" create temporal mask template for window size (kept for API compatibility) """
def create_temporal_mask_for_window(window, max_len):
    margin = window // 2
    mask = torch.zeros(max_len+1, max_len+1)
    mask[:, 0] = 1
    for i in range(max_len+1):
        mask[i, max(0, i - margin):min(max_len + 1, i + margin + 2)] = 1
    return mask

# TODO: move to utils
def compute_vertex_area_weights(vertices, faces, normalize=True, eps=1e-8):
    """
    Compute per-vertex surface area weights using triangle areas.

    Args:
        vertices: (V, 3) array of vertex positions
        faces: (F, 3) array of triangle indices into vertices
        normalize: if True, normalize so sum(weights) == 1
        eps: small value to avoid division by zero

    Returns:
        weights: (V,) array of area weights per vertex
    """
    V = vertices.shape[0]
    vertex_area = np.zeros(V)

    # Get triangle vertex positions
    v0 = vertices[faces[:, 0]]  # (F, 3)
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    # Compute triangle areas: 0.5 * ||(v1 - v0) x (v2 - v0)||
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)  # (F,)

    # Accumulate 1/3 of each face area to its 3 vertices
    for i in range(3):
        np.add.at(vertex_area, faces[:, i], tri_areas / 3.0)

    if normalize:
        total_area = vertex_area.sum()
        if total_area < eps:
            raise ValueError("Total surface area is zero; check input mesh.")
        vertex_area /= total_area
    return vertex_area

class MotionDataset(data.Dataset):
    """
    Adapted to return SINGLE FRAMES (poses).
    Each item corresponds to (file_name, frame_index) instead of a whole sequence.
    """
    def __init__(self, opt, cond_dict, temporal_window, t5_name, balanced):
        print("in MotionDataset constructor (POSE mode)")
        self.opt = opt
        self.max_length = 1                # not used in pose mode, kept for compatibility
        self.pointer = 0                   # not used in pose mode
        self.max_motion_length = opt.max_motion_length
        self.cond_dict = cond_dict
        self.balanced = balanced

        data_dict = {}
        new_name_list, length_list = [], []

        self.t5_conditioner = T5Conditioner(
            name=t5_name, finetune=False, word_dropout=0.0, normalize_text=False, device='cuda'
        )

        # Load motions & per-object meta
        for object_type in self.cond_dict.keys():
            parents = self.cond_dict[object_type]['parents']
            parents[0] = -1  # root has no parent
            tpos_first_frame = self.cond_dict[object_type]['joints']
            joint_relations = self.cond_dict[object_type]['joint_relations']
            joints_graph_dist = self.cond_dict[object_type]['joints_graph_dist']
            # joints_names = self.cond_dict[object_type]['joint_names']
            # joints_names_embs = self.encode_joints_names(joints_names).detach().cpu().numpy()
            kinematic_chains = self.cond_dict[object_type]['kinematic_chains']
            vertices = self.cond_dict[object_type]['vertices']
            faces = self.cond_dict[object_type]['faces']
            skinning_weights = self.cond_dict[object_type]['skinning_weights']
            joint_feats = self.cond_dict[object_type].get('joint_features', None)
            if joint_feats is None:
                # joint_feats = np.zeros((len(parents), 768), dtype=np.float32)
                print("no joint_features, skip ", object_type)
                continue # skip instead
            else:
                joint_feats = np.asarray(joint_feats)
            
            # compute vertex area weights for loss weighting
            area_weights = compute_vertex_area_weights(vertices, faces, normalize=True)
            self.cond_dict[object_type]['vertex_area_weights'] = area_weights
        
            object_motions = [f for f in os.listdir(opt.pose_dir) if f.startswith(f'{object_type}_')]
            for name in object_motions:
                # try:
                if 1:
                    pose_data = np.load(pjoin(opt.pose_dir, name), allow_pickle=True).item()
                    motion = pose_data['deformed_joints'][None, :] if pose_data['deformed_joints'].ndim == 2 else pose_data['deformed_joints']  # (T, J, D)
                    if pose_data['vertices_optim']:
                        vertices_target = pose_data['vertices_optim'][None, :] if pose_data['vertices_optim'].ndim == 2 else pose_data['vertices_optim']  # (T, N, 3)
                    else:
                        vertices_target = np.zeros((motion.shape[0], vertices.shape[0], 3))  # dummy target if not available
                    
                    data_dict[name] = {
                        'motion': motion,
                        'length': len(motion),
                        'object_type': object_type,
                        'parents': parents,
                        'joints_graph_dist': joints_graph_dist,
                        'joints_relations': joint_relations,
                        'tpos_first_frame': tpos_first_frame,
                        # 'joints_names_embs': joints_names_embs,
                        'joints_names_embs': joint_feats,
                        'kinematic_chains': kinematic_chains,
                        'vertices': vertices,
                        'faces': faces,
                        'skinning_weights': skinning_weights,
                        'vertices_target': vertices_target,
                        'vertex_area_weights': area_weights,
                    }
                    new_name_list.append(name)
                    length_list.append(len(motion))
                # except Exception:
                #     print(f"Failed to load motion {name}, skipping.")
                #     pass

        # Motion-level bookkeeping (kept for metadata / balancing)
        if len(new_name_list) == 0:
            raise RuntimeError("No motions found. Check opt.motion_dir and filename prefixes.")
        name_list, length_list = zip(*sorted(zip(new_name_list, length_list), key=lambda x: x[1]))
        self.length_arr = np.array(length_list)
        self.data_dict = data_dict
        self.name_list = name_list

        # Pose-level index: list of (file_name, frame_idx)
        self.frame_entries = []
        for name in self.name_list:
            L = self.data_dict[name]['length']
            for f_idx in range(L):
                self.frame_entries.append((name, f_idx))

        # Keep the temporal mask template for API compatibility (often unused in pose mode)
        self.temporal_mask_template = create_temporal_mask_for_window(temporal_window, self.max_motion_length)

    def reset_max_len(self, length):
        # No-op in pose mode; kept for compatibility
        print(f"[pose mode] reset_max_len called with {length}; ignoring (single-frame dataset).")
        self.max_length = 1

    def encode_joints_names(self, joints_names):  # joints names should be padded with None to be of max_len
        names_tokens = self.t5_conditioner.tokenize(joints_names)
        embs = self.t5_conditioner(names_tokens)
        return embs

    def inv_transform(self, x, y):
        mean = self.cond_dict[y['object_type']]['mean']
        std = self.cond_dict[y['object_type']]['std']
        return x * std + mean

    def augment(self, data):
        object_type = data['object_type']
    
        # aug_type = 0 # disable augmentation for now
        aug_type = random.choice([0, 1, 2])

        mean = self.cond_dict[object_type]['mean'][:, :self.opt.feature_len]
        std = self.cond_dict[object_type]['std'][:, :self.opt.feature_len]

        if aug_type == 0:  # no augmentation
            return (data['motion'], data['length'], 
                    data['object_type'], data['parents'],
                    data['joints_graph_dist'], data['joints_relations'],
                    data['tpos_first_frame'], data['joints_names_embs'], 
                    data['kinematic_chains'], 
                    data['vertices'], data['faces'], 
                    data['skinning_weights'], data['vertices_target'],
                    data['vertex_area_weights'],
                    mean, std)
        elif aug_type == 1:  # remove joints
            removal_rate = random.choice([0.1, 0.2, 0.3])
            return remove_joints_augmentation(data, removal_rate, mean, std)
        else:  # add joint
            return add_joint_augmentation(data, mean, std)

    def __len__(self):
        return len(self.frame_entries)

    def __getitem__(self, item):
        """
        Returns a SINGLE POSE (J, D) and meta.
        To preserve downstream expectations, we keep return order and shapes where sensible.
        """
        name, f_idx = self.frame_entries[item]
        data = self.data_dict[name]

        # Apply (joint) augmentation at motion level (does not change temporal length)
        (motion, m_length, object_type, parents, joints_graph_dist, joints_relations,
         tpos_first_frame, joints_names_embs, kinematic_chains, 
         vertices, faces, skinning_weights, vertices_target, vertex_area_weights, 
         mean, std) = self.augment(data)

        # --- Z-Normalization of the single frame ---
        std = std + 1e-6  # stability
        pose = motion[f_idx]                      # (J, D)
        pose = (pose - mean) / std
        pose = np.nan_to_num(pose)
        pose = pose[None, ...]                # >>> (1, J, F) so collate sees a sequence of length 1

        # # normalize t-pose too (kept for models that use it)
        tpos_first_frame = (tpos_first_frame - mean) / std
        tpos_first_frame = np.nan_to_num(tpos_first_frame)
        
        # select the frame from vertices_target
        vertices_target = data['vertices_target'][f_idx][None, ...]  # (1, N, 3)
                
        # Keep API compatibility:
        # motion -> pose (J, D)
        # m_length -> 1
        # temporal_mask_template -> kept as-is (often unused for poses)
        # ind -> f_idx (acts as "start index" in sequence code)
        # self.opt.max_joints -> unchanged
        return (pose,                          # 0: (1, J, F) single frame
                1,                             # 1: m_length = 1
                parents,                       # 2
                tpos_first_frame,              # 3
                self.temporal_mask_template,   # 4 (legacy; unused for single frames)
                joints_graph_dist,             # 5
                joints_relations,              # 6
                object_type,                   # 7
                joints_names_embs,             # 8
                vertices,                      # 9
                faces,                         # 10
                skinning_weights,              # 11
                vertices_target,               # 12
                vertex_area_weights,           # 13
                mean,                          # 14
                std,                           # 15
                self.opt.max_joints)           # 16

class TruebonesSampler(WeightedRandomSampler):
    """
    Balanced sampling across object types **at the frame level**.
    """
    def __init__(self, data_source):
        num_samples = len(data_source)
        md = data_source.motion_dataset

        # Map each frame entry to its object type
        object_types = list(md.cond_dict.keys())
        total_frames = len(md.frame_entries)
        weights = np.zeros(total_frames, dtype=np.float64)

        # Build indices per object type at the frame level
        frames_by_type = {obj: [] for obj in object_types}
        for i, (name, _) in enumerate(md.frame_entries):
            obj_type = md.data_dict[name]['object_type']
            frames_by_type[obj_type].append(i)

        # Assign equal share to each object type; uniform within type
        object_share = 1.0 / max(1, len(object_types))
        for obj in object_types:
            idxs = frames_by_type[obj]
            if len(idxs) == 0:
                continue
            per_frame_prob = object_share / len(idxs)
            weights[idxs] = per_frame_prob
            
        print(f"[TruebonesSampler] Final stats — min: {weights.min():.6f}, max: {weights.max():.6f}, mean: {weights.mean():.6f}")

        super().__init__(num_samples=num_samples, weights=torch.from_numpy(weights))

class Truebones(data.Dataset):
    def __init__(self, split="train", temporal_window=31, t5_name='t5-base', **kwargs):
        print("in TruebonesMixedJoints constructor (POSE mode)")
        abs_base_path = '.'
        device = None
        opt = get_opt(device)
        opt.motion_dir = pjoin(abs_base_path, opt.motion_dir)
        opt.data_root = pjoin(abs_base_path, opt.data_root)

        # Not directly used for pose mode, but some code may still read it.
        opt.max_motion_length = min(opt.max_motion_length, kwargs.get('num_frames', opt.max_motion_length))

        self.opt = opt
        self.balanced = kwargs['balanced']
        self.objects_subset = kwargs['objects_subset']

        print('Loading Truebones dataset (pose)')
        cond_dict = np.load(opt.cond_file, allow_pickle=True).item()

        if self.objects_subset:
            subset = opt.subsets_dict[self.objects_subset]
            cond_dict = {k: cond_dict[k] if k in cond_dict else None for k in subset if k in cond_dict}
            print(f'Dataset subset {self.objects_subset} consists of {len(cond_dict.keys())} characters')
        else:
            print(f"Use all data from dataset consists of {len(cond_dict.keys())} characters")

        self.split_file = pjoin(opt.data_root, f'{split}.txt')
        self.motion_dataset = MotionDataset(self.opt, cond_dict, temporal_window, t5_name, self.balanced)
        assert len(self.motion_dataset) >= 1, (
            'You loaded an empty dataset; check that motion files exist as described in the README.'
        )
        print("Truebones (pose) dataset size (frames): %d" % len(self.motion_dataset))

    def __getitem__(self, item):
        return self.motion_dataset.__getitem__(item)

    def __len__(self):
        return self.motion_dataset.__len__()
    
    

# class PoseMagnitudeBalancedSampler(WeightedRandomSampler):
#     """
#     Balanced sampling within each species based on pose magnitude.
#     Poses with larger L2 distance from the species mean are sampled more often.
#     """

#     def __init__(self, data_source, power=1.0, eps=1e-4):
#         """
#         Args:
#             data_source: instance of Dataset with motion_dataset.frame_entries and cond_dict
#             power: controls sharpness of sampling weights
#             eps: small offset to avoid zero weights
#         """
#         num_samples = len(data_source)
#         md = data_source.motion_dataset
#         total_frames = len(md.frame_entries)

#         species_pose_mags = defaultdict(list)
#         weights = np.zeros(total_frames, dtype=np.float64)

#         print("[Sampler] Computing per-species pose magnitudes...")

#         # First pass: collect all pose magnitudes per species
#         for i, (name, f_idx) in enumerate(md.frame_entries):
#             data = md.data_dict[name]
#             obj_type = data['object_type']

#             # Recover pose and mean in unnormalized space
#             mean = md.cond_dict[obj_type]['mean'][:, :3]
#             std = md.cond_dict[obj_type]['std'][:, :3] + 1e-6

#             pose = data['motion'][f_idx, :, :3] * std + mean  # (J, 3)
#             pose_mag = np.linalg.norm(pose - mean, axis=1).mean()

#             species_pose_mags[obj_type].append(pose_mag)

#         # Second pass: normalize pose mags within each species and assign weights
#         species_mags_np = {
#             k: np.array(v) for k, v in species_pose_mags.items()
#         }
#         species_normed_mags = {}
#         for species, mags in species_mags_np.items():
#             min_m = mags.min()
#             max_m = mags.max()
#             range_m = max_m - min_m + 1e-6
#             species_normed_mags[species] = ((mags - min_m) / range_m + eps) ** power

#         # Third pass: assign normalized weights to frame indices
#         species_counter = defaultdict(int)
#         for i, (name, f_idx) in enumerate(md.frame_entries):
#             obj_type = md.data_dict[name]['object_type']
#             local_idx = species_counter[obj_type]
#             weights[i] = species_normed_mags[obj_type][local_idx]
#             species_counter[obj_type] += 1

#         # Normalize all weights
#         weights /= weights.sum()

#         print(f"[Sampler] Final stats — min: {weights.min():.6f}, max: {weights.max():.6f}, mean: {weights.mean():.6f}")

#         super().__init__(num_samples=num_samples, weights=torch.from_numpy(weights), replacement=True)

# pose_frequency_balanced_sampler_hierarchical_from_cond_no_unnorm_pose_cap_fixed_with_log.py
#
# Prints a detailed DEBUG log file to confirm the capped sampler behaves as expected.
#
# What this logs:
# 1) Global summary:
#    - total_frames, #species/#individuals/#skeletons
#    - cap, k, power, bandwidth_mode
#    - global weight min/max/mean
# 2) Cap effectiveness:
#    - fraction of skeletons whose pose_w_max hits the cap (>= cap - tol)
#    - distribution of pose_w_max_before and pose_w_max_after (min/med/max)
#    - distribution of rho_min across skeletons
# 3) Worst offenders:
#    - top-K skeletons by pose_w_max_before, with before/after and rho_min
#    - top-K skeletons by lowest rho_min
# 4) Top-K frames by final global weight:
#    - (weight, gi, cond_key, species/indiv/skel, name, f_idx)
# 5) For each of the top-K frames:
#    - also logs that skeleton’s (rho_min, pose_w_max_before/after)
#
# NOTE: Does NOT unnormalize poses.
# NOTE: Enforces TRUE cap via normalize_with_max_cap.

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, TextIO


from utils.sample_util import bone_length_weights_from_rest, build_pose_features_bone_weighted

# -----------------------------
# Helpers
# -----------------------------
def parse_video_id(video_id: str) -> Tuple[str, str]:
    s = (video_id or "").strip()
    if "_" in s:
        a, b = s.split("_", 1)
        return (a.strip() or "000"), (b.strip() or "00")
    return (s or "000"), "00"


def parse_indiv_skel_from_cond_key(cond_key: str) -> Tuple[str, str]:
    s = (cond_key or "").strip()
    if "___" not in s:
        return "000", "00"
    _, tail = s.split("___", 1)
    tail = tail.strip()
    if "_" in tail:
        a, b = tail.split("_", 1)
        return (a.strip() or "000"), (b.strip() or "00")
    return (tail or "000"), "00"


def _sanitize_parents(parents: np.ndarray) -> np.ndarray:
    p = np.asarray(parents, dtype=np.int64).copy()
    if p.ndim != 1:
        raise ValueError(f"parents must be (J,), got {p.shape}")
    if p.size == 0:
        return p
    J = p.shape[0]
    for j in range(1, J):
        if p[j] < 0 or p[j] >= J:
            p[j] = 0
    return p


def _get_rest_for_bone_weights(cond_entry: dict) -> np.ndarray:
    if "mean" in cond_entry:
        rest = np.asarray(cond_entry["mean"][:, :3], dtype=np.float64)
    elif "joints" in cond_entry:
        rest = np.asarray(cond_entry["joints"][:, :3], dtype=np.float64)
    else:
        raise KeyError("cond entry missing both 'mean' and 'joints' needed for bone weights.")
    if rest.ndim != 2 or rest.shape[1] < 3:
        raise ValueError(f"rest must be (J,3), got {rest.shape}")
    return rest


def _try_get_sklearn_nn():
    try:
        from sklearn.neighbors import NearestNeighbors  # type: ignore
        return NearestNeighbors
    except Exception:
        return None


def knn_distances_euclidean(
    X: np.ndarray,
    k: int,
    *,
    chunk_size: int = 2048,
    use_sklearn_if_available: bool = True,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    N = X.shape[0]
    if N <= 1:
        return np.zeros((N, 0), dtype=np.float32)
    k_eff = int(min(max(1, k), N - 1))

    if use_sklearn_if_available:
        NN = _try_get_sklearn_nn()
        if NN is not None:
            nbrs = NN(n_neighbors=k_eff + 1, algorithm="auto", metric="euclidean")
            nbrs.fit(X)
            dists, _ = nbrs.kneighbors(X, return_distance=True)
            return np.asarray(dists[:, 1:], dtype=np.float32)

    Xt = torch.from_numpy(X)
    x2 = (Xt * Xt).sum(dim=1, keepdim=True)
    out_list = []
    C = int(chunk_size)
    for start in range(0, N, C):
        end = min(N, start + C)
        Xc = Xt[start:end]
        c2 = (Xc * Xc).sum(dim=1, keepdim=True)
        sqdist = c2 + x2.T - 2.0 * (Xc @ Xt.T)
        sqdist = torch.clamp(sqdist, min=0.0)
        for r in range(end - start):
            sqdist[r, start + r] = float("inf")
        vals, _ = torch.topk(sqdist, k=k_eff, dim=1, largest=False, sorted=True)
        out_list.append(torch.sqrt(vals).cpu().numpy().astype(np.float32))
    return np.concatenate(out_list, axis=0)


def knn_kde_density_from_knn_dists(
    knn_d: np.ndarray,
    *,
    eps: float = 1e-12,
    bandwidth_mode: str = "per_skeleton_median_knn",
    fixed_bandwidth: float = 1.0,
) -> np.ndarray:
    knn_d = np.asarray(knn_d, dtype=np.float64)
    N = knn_d.shape[0]
    if N == 0:
        return np.zeros((0,), dtype=np.float64)
    if knn_d.size == 0:
        return np.ones((N,), dtype=np.float64)

    if bandwidth_mode == "fixed":
        h = float(fixed_bandwidth)
    else:
        h = float(np.median(knn_d.reshape(-1)))
        if not np.isfinite(h) or h <= 0:
            h = 1.0

    h = float(max(h, eps))
    rho = np.exp(-(knn_d * knn_d) / (2.0 * h * h)).mean(axis=1)
    return np.asarray(rho, dtype=np.float64)


def resolve_cond_key(*, md, name: str) -> str:
    cond = md.cond_dict
    data = md.data_dict[name]

    obj_type_field = str(data.get("object_type", "")).strip()
    if obj_type_field in cond:
        return obj_type_field

    species = obj_type_field
    vid = str(data.get("video_id", "")).strip()
    if species and vid:
        cand = f"{species}___{vid}"
        if cand in cond:
            return cand

    if species:
        prefix = f"{species}___"
        matches = [k for k in cond.keys() if isinstance(k, str) and k.startswith(prefix)]
        if len(matches) == 1:
            return matches[0]

    raise KeyError(
        f"Could not resolve cond key for name='{name}'. "
        f"data.object_type='{obj_type_field}' data.video_id='{data.get('video_id', None)}'."
    )


def normalize_with_max_cap(p0: np.ndarray, cap: float, eps: float = 1e-12) -> np.ndarray:
    """
    Enforce sum(p)=1 and p_i<=cap (hard) by iterative water-filling.
    Expects p0 to be nonnegative (not necessarily normalized).
    """
    p0 = np.asarray(p0, dtype=np.float64)
    N = p0.size
    if N == 0:
        return p0
    if cap <= 0 or not np.isfinite(cap):
        return np.ones((N,), dtype=np.float64) / float(N)
    if cap < 1.0 / float(N):
        return np.ones((N,), dtype=np.float64) / float(N)

    w = np.maximum(p0, 0.0)
    s = float(w.sum())
    if not np.isfinite(s) or s <= 0:
        return np.ones((N,), dtype=np.float64) / float(N)

    free = np.ones((N,), dtype=bool)
    p = np.zeros((N,), dtype=np.float64)
    remaining = 1.0

    for _ in range(N + 1):
        wf = w[free]
        sf = float(wf.sum())
        if not np.isfinite(sf) or sf <= 0:
            nf = int(np.sum(free))
            if nf > 0:
                p[free] = remaining / float(nf)
            break

        p_free = remaining * (wf / sf)
        viol = p_free > cap + eps
        if not np.any(viol):
            p[free] = p_free
            break

        free_idx = np.flatnonzero(free)
        viol_idx = free_idx[np.flatnonzero(viol)]
        p[viol_idx] = cap
        free[viol_idx] = False
        remaining = 1.0 - float(np.sum(p))
        if remaining <= 0:
            break

    p = np.maximum(p, 0.0)
    ps = float(p.sum())
    if not np.isfinite(ps) or ps <= 0:
        return np.ones((N,), dtype=np.float64) / float(N)
    p = p / ps
    p = np.minimum(p, cap)
    p = p / float(p.sum())
    return p


def _open_log(log_path: str) -> TextIO:
    log_path = os.path.expanduser(str(log_path))
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    header = time.strftime("%Y-%m-%d %H:%M:%S")
    f.write(f"# PoseFrequencyBalancedSampler cap-fixed detailed log\n# created: {header}\n\n")
    f.flush()
    return f


def _fmt_stats(x: np.ndarray) -> str:
    if x.size == 0:
        return "empty"
    return f"min={x.min():.6g} med={np.median(x):.6g} max={x.max():.6g} mean={x.mean():.6g}"


@dataclass
class _SkelStats:
    cond_key: str
    species: str
    indiv: str
    skel: str
    N: int
    rho_min: float
    rho_med: float
    rho_max: float
    pose_w_max_before: float
    pose_w_max_after: float
    # for locating “worst” pose quickly
    worst_local_i: int
    worst_gi: int
    worst_name: str
    worst_f_idx: int


class PoseFrequencyBalancedSampler(WeightedRandomSampler):
    """
    Capped hierarchical sampler with detailed log file.
    """

    def __init__(
        self,
        data_source,
        k: int = 32,
        power: float = 1.0,
        eps: float = 1e-6,
        chunk_size: int = 2048,
        use_sklearn_if_available: bool = True,
        bandwidth_mode: str = "per_skeleton_median_knn",
        fixed_bandwidth: float = 1.0,
        pose_w_cap: Optional[float] = 0.20,
        verbose: bool = True,
        log_path: Optional[str] = None,
        topk: int = 50,
        cap_hit_tol: float = 1e-6,
    ):
        num_samples = len(data_source)

        md = data_source.motion_dataset
        entries: List[Tuple[str, int]] = list(md.frame_entries)
        total_frames = len(entries)

        if not hasattr(md, "cond_dict") or md.cond_dict is None:
            raise RuntimeError("md.cond_dict not found (expected loaded from cond.npy).")

        log_f = _open_log(log_path) if log_path else None

        def log(msg: str = "") -> None:
            if log_f is not None:
                log_f.write(msg + "\n")

        weights = np.zeros(total_frames, dtype=np.float64)

        # Group by skeleton cond_key
        frames_by_skel: Dict[str, List[int]] = defaultdict(list)
        for gi, (name, _) in enumerate(entries):
            cond_key = resolve_cond_key(md=md, name=name)
            frames_by_skel[cond_key].append(int(gi))

        # Hierarchy mapping + skeleton counts per individual
        by_species: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        for cond_key in frames_by_skel.keys():
            if cond_key not in md.cond_dict:
                continue
            c = md.cond_dict[cond_key]
            species = str(c.get("object_type", "")).strip() or (cond_key.split("___", 1)[0] if "___" in cond_key else cond_key)
            vid = str(c.get("video_id", "")).strip()
            indiv, skel = parse_video_id(vid) if vid else parse_indiv_skel_from_cond_key(cond_key)
            by_species[species][indiv].append(cond_key)

        species_list = sorted(by_species.keys())
        S = len(species_list)
        if S == 0:
            raise RuntimeError("No species found; cannot build sampler.")

        # Logging: global header
        log(f"Truebones (pose) dataset size (frames): {total_frames}")
        n_indiv = sum(len(by_species[s].keys()) for s in species_list)
        log(f"[cap-fixed] total_frames={total_frames} #species={S} #individuals={n_indiv} #skeletons={len(frames_by_skel)}")
        log(f"[cap-fixed] k={k} power={power} bandwidth_mode={bandwidth_mode} fixed_bandwidth={fixed_bandwidth} pose_w_cap={pose_w_cap}")
        log("")

        # per-skeleton pose weights and skeleton raw weights
        pose_weights_by_skel: Dict[str, np.ndarray] = {}
        skel_raw_by_skel: Dict[str, float] = {}
        stats: List[_SkelStats] = []

        for cond_key, idxs in frames_by_skel.items():
            idxs = list(idxs)
            N = len(idxs)
            if N == 0:
                continue

            c = md.cond_dict.get(cond_key, None)
            if c is None or N <= 1:
                p = np.ones((N,), dtype=np.float64) / max(1.0, float(N))
                pose_weights_by_skel[cond_key] = p
                skel_raw_by_skel[cond_key] = 1.0
                continue

            species = str(c.get("object_type", "")).strip() or (cond_key.split("___", 1)[0] if "___" in cond_key else cond_key)
            vid = str(c.get("video_id", "")).strip()
            indiv, skel = parse_video_id(vid) if vid else parse_indiv_skel_from_cond_key(cond_key)

            parents = _sanitize_parents(np.asarray(c["parents"], dtype=np.int64))
            rest = _get_rest_for_bone_weights(c)
            J = rest.shape[0]

            if J < 2:
                p = np.ones((N,), dtype=np.float64) / float(N)
                pose_weights_by_skel[cond_key] = p
                skel_raw_by_skel[cond_key] = 1.0
                continue

            wj = bone_length_weights_from_rest(rest, parents, eps=1e-8, normalize_mean_to_one=True)

            poses = np.zeros((N, J, 3), dtype=np.float32)
            meta: List[Tuple[int, str, int]] = []
            for li, gi in enumerate(idxs):
                name, f_idx = entries[gi]
                pose = np.asarray(md.data_dict[name]["motion"][f_idx, :, :3], dtype=np.float32)
                if pose.shape[0] != J:
                    raise ValueError(
                        f"[cap-fixed] Joint mismatch cond_key={cond_key}: cond J={J} vs pose J={pose.shape[0]} (name={name}, f_idx={f_idx})"
                    )
                poses[li] = pose
                meta.append((int(gi), str(name), int(f_idx)))

            X = build_pose_features_bone_weighted(poses, wj, eps=1e-12)

            kk = int(min(max(1, int(k)), N - 1))
            knn_d = knn_distances_euclidean(X, kk, chunk_size=chunk_size, use_sklearn_if_available=use_sklearn_if_available)
            rho = knn_kde_density_from_knn_dists(knn_d, eps=1e-12, bandwidth_mode=bandwidth_mode, fixed_bandwidth=fixed_bandwidth)

            raw = (1.0 / (rho + float(eps))) ** float(power)
            raw = np.asarray(raw, dtype=np.float64)
            sraw = float(raw.sum())
            p0 = (raw / sraw) if (np.isfinite(sraw) and sraw > 0) else (np.ones((N,), dtype=np.float64) / float(N))

            p0_max = float(p0.max())
            if pose_w_cap is None:
                p = p0
            else:
                p = normalize_with_max_cap(p0, float(pose_w_cap))

            pose_weights_by_skel[cond_key] = p

            rho_sum = float(np.sum(rho))
            skel_raw_by_skel[cond_key] = float(1.0 / (rho_sum + float(eps)))

            worst_local_i = int(np.argmin(rho))
            worst_gi, worst_name, worst_f_idx = meta[worst_local_i]

            stats.append(
                _SkelStats(
                    cond_key=cond_key,
                    species=species,
                    indiv=indiv,
                    skel=skel,
                    N=N,
                    rho_min=float(np.min(rho)),
                    rho_med=float(np.median(rho)),
                    rho_max=float(np.max(rho)),
                    pose_w_max_before=p0_max,
                    pose_w_max_after=float(p.max()),
                    worst_local_i=worst_local_i,
                    worst_gi=worst_gi,
                    worst_name=worst_name,
                    worst_f_idx=worst_f_idx,
                )
            )

        # Build final weights following hierarchy
        skels_per_indiv = []
        for species in species_list:
            indiv_map = by_species[species]
            for indiv, skels in indiv_map.items():
                skels = list(dict.fromkeys(skels))
                skels_per_indiv.append(len(skels))

        for species in species_list:
            indiv_map = by_species[species]
            indiv_list = sorted(indiv_map.keys())
            I = len(indiv_list)
            if I == 0:
                continue
            species_mass = 1.0 / float(S)
            indiv_mass = species_mass / float(I)

            for indiv in indiv_list:
                skels = list(dict.fromkeys(indiv_map[indiv]))
                if not skels:
                    continue

                raw = np.array([skel_raw_by_skel.get(sk, 1.0) for sk in skels], dtype=np.float64)
                rs = float(raw.sum())
                skel_mass = (raw / rs) if (np.isfinite(rs) and rs > 0) else (np.ones((len(skels),)) / float(len(skels)))

                for si, cond_key in enumerate(skels):
                    idxs = frames_by_skel.get(cond_key, [])
                    if not idxs:
                        continue
                    pose_w = pose_weights_by_skel.get(cond_key, None)
                    if pose_w is None or len(pose_w) != len(idxs):
                        pose_w = np.ones((len(idxs),), dtype=np.float64) / float(len(idxs))

                    base = indiv_mass * float(skel_mass[si])
                    for li, gi in enumerate(idxs):
                        weights[gi] = base * float(pose_w[li])

        # Global normalize
        wsum = float(weights.sum())
        if not np.isfinite(wsum) or wsum <= 0:
            raise ValueError(f"[cap-fixed] Bad global weight sum: {wsum}")
        weights = weights / wsum

        # -----------------------------
        # Logging summaries
        # -----------------------------
        log(f"[cap-fixed] Global weights: min={weights.min():.6e} max={weights.max():.6e} mean={weights.mean():.6e} sum={weights.sum():.6f}")
        log(f"[cap-fixed] skeletons per individual: {_fmt_stats(np.asarray(skels_per_indiv, dtype=np.float64))}")
        log("")

        if stats:
            rho_min_all = np.asarray([s.rho_min for s in stats], dtype=np.float64)
            pw_before = np.asarray([s.pose_w_max_before for s in stats], dtype=np.float64)
            pw_after = np.asarray([s.pose_w_max_after for s in stats], dtype=np.float64)

            log(f"[cap-fixed] rho_min across skeletons: {_fmt_stats(rho_min_all)}")
            log(f"[cap-fixed] pose_w_max_before across skeletons: {_fmt_stats(pw_before)}")
            log(f"[cap-fixed] pose_w_max_after  across skeletons: {_fmt_stats(pw_after)}")

            if pose_w_cap is not None:
                cap = float(pose_w_cap)
                hit = pw_after >= (cap - float(cap_hit_tol))
                frac_hit = float(np.mean(hit)) if hit.size else 0.0
                log(f"[cap-fixed] cap-hit fraction: {frac_hit:.6f}  ({int(np.sum(hit))}/{hit.size})  tol={cap_hit_tol}")
            log("")

            K = int(max(1, topk))

            log(f"[cap-fixed] Top-{min(K, len(stats))} skeletons by HIGHEST pose_w_max_before:")
            for s in sorted(stats, key=lambda x: x.pose_w_max_before, reverse=True)[:K]:
                log(
                    f"  - {s.cond_key} (species={s.species} indiv={s.indiv} skel={s.skel}) N={s.N} "
                    f"pose_w_max_before={s.pose_w_max_before:.6g} -> after={s.pose_w_max_after:.6g} "
                    f"rho_min={s.rho_min:.6g} worst=(i={s.worst_local_i},gi={s.worst_gi},f={s.worst_f_idx},name={s.worst_name})"
                )
            log("")

            log(f"[cap-fixed] Top-{min(K, len(stats))} skeletons by LOWEST rho_min:")
            for s in sorted(stats, key=lambda x: x.rho_min)[:K]:
                log(
                    f"  - {s.cond_key} (species={s.species} indiv={s.indiv} skel={s.skel}) N={s.N} "
                    f"rho_min={s.rho_min:.6g} rho_med={s.rho_med:.6g} rho_max={s.rho_max:.6g} "
                    f"pose_w_max_before={s.pose_w_max_before:.6g} -> after={s.pose_w_max_after:.6g} "
                    f"worst=(i={s.worst_local_i},gi={s.worst_gi},f={s.worst_f_idx},name={s.worst_name})"
                )
            log("")

        # Top-K frames by global weight
        Kf = int(max(1, topk))
        top_idx = np.argsort(-weights)[:Kf]
        log(f"[cap-fixed] Top-{len(top_idx)} FRAMES by global weight:")
        for rank, gi in enumerate(top_idx):
            name, f_idx = entries[int(gi)]
            cond_key = resolve_cond_key(md=md, name=name)
            c = md.cond_dict.get(cond_key, {})
            sp = str(c.get("object_type", "")).strip() or (cond_key.split("___", 1)[0] if "___" in cond_key else cond_key)
            vid = str(c.get("video_id", "")).strip()
            indiv, skel = parse_video_id(vid) if vid else parse_indiv_skel_from_cond_key(cond_key)
            w = float(weights[int(gi)])

            # attach skeleton stats if available
            st = None
            # linear scan is OK for small Kf; avoid dicting heavy objects
            # but we can speed it up with a dict lookup:
            # (build once)
            log(f"  #{rank:03d} w={w:.6e} gi={int(gi)} cond_key={cond_key} (species={sp} indiv={indiv} skel={skel}) name={name} f_idx={int(f_idx)}")
        log("")

        if log_f is not None:
            log_f.flush()
            log_f.close()
            if verbose:
                print(f"[cap-fixed] Wrote detailed log to: {os.path.abspath(os.path.expanduser(log_path))}")

        super().__init__(
            weights=torch.from_numpy(weights),
            num_samples=num_samples,
            replacement=True,
        )