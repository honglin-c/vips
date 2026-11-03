import statistics
import numpy as np

# ---------------------------------------------------------------------------
# Dataset locations (relative to the repository root)
# ---------------------------------------------------------------------------
# Processed training set: contains cond.npy, poses/ and metadata.txt.
# Training, and sampling without --cond_path, read from this directory.
DATASET_DIR = "dataset/all_100_processed_v3"

# Raw output of the video-to-pose data pipeline, used by `utils.create_dataset`
# to build a processed training set. Override with --raw_data_dir.
RAW_DATA_DIR = "data/raw_train"

# Raw output of the reconstruction + rigging stages, used by
# `utils.create_dataset_test` to build a test set. Override with
# --raw_data_dir / --dataset_dir.
TEST_RAW_DATA_DIR = "data/raw_test"
TEST_DATASET_DIR = "dataset/test"

# Sub-directories of a processed dataset
POSE_DIR = "poses"
JOINT_FEATS_DIR = "features/joint_features"
VIS_DIR = "visualizations"
RIGS_DIR = "inputs"
MOTION_DIR = "motions"
FBXS_DIR = "fbxs"
POINTS_DIR = "points"
TPOSE_DIR = "tposes"

FOOT_CONTACT_HEIGHT_THRESH = 0.3
FOOT_CONTACT_VEL_THRESH = 0.002
MAX_PATH_LEN = 5.

OBJECT_SUBSETS_DICT = {}

MAX_JOINTS=60
FPS=1
FEATS_LEN=3
SMPL_OFFSETS = np.array([[ 0.0000,  0.0000,  0.0000],
        [ 0.1031,  0.0000,  0.0000],
        [-0.1099,  0.0000,  0.0000],
        [ 0.0000,  0.1316,  0.0000],
        [ 0.0000, -0.3936,  0.0000],
        [ 0.0000, -0.3902,  0.0000],
        [ 0.0000,  0.1432,  0.0000],
        [ 0.0000, -0.4324,  0.0000],
        [ 0.0000, -0.4256,  0.0000],
        [ 0.0000,  0.0574,  0.0000],
        [ 0.0000,  0.0000,  0.1434],
        [ 0.0000,  0.0000,  0.1494],
        [ 0.0000,  0.2194,  0.0000],
        [ 0.1375,  0.0000,  0.0000],
        [-0.1434,  0.0000,  0.0000],
        [ 0.0000,  0.0000,  0.1030],
        [ 0.0000, -0.1316,  0.0000],
        [ 0.0000, -0.1230,  0.0000],
        [ 0.0000, -0.2568,  0.0000],
        [ 0.0000, -0.2631,  0.0000],
        [ 0.0000, -0.2660,  0.0000],
        [ 0.0000, -0.2699,  0.0000]])
HML_AVG_BONELEN = statistics.mean(np.linalg.norm(SMPL_OFFSETS[1:], axis=1))
