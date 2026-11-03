from argparse import Namespace
import re
from os.path import join as pjoin
from data_loaders.truebones.truebones_utils.param_utils import MAX_JOINTS, FEATS_LEN, MAX_PATH_LEN, FPS, OBJECT_SUBSETS_DICT, DATASET_DIR, MOTION_DIR, FBXS_DIR, POINTS_DIR, RIGS_DIR, POSE_DIR, JOINT_FEATS_DIR


def is_float(numStr):
    flag = False
    numStr = str(numStr).strip().lstrip('-').lstrip('+')   
    try:
        reg = re.compile(r'^[-+]?[0-9]+\.[0-9]+$')
        res = reg.match(str(numStr))
        if res:
            flag = True
    except Exception as ex:
        print("is_float() - error: " + str(ex))
    return flag


def is_number(numStr):
    flag = False
    numStr = str(numStr).strip().lstrip('-').lstrip('+')    # 去除正数(+)、负数(-)符号
    if str(numStr).isdigit():
        flag = True
    return flag


def get_opt(device, data_root=None):
    opt = Namespace()
    opt.data_root = data_root if data_root is not None else DATASET_DIR
    opt.cond_file = pjoin(opt.data_root, 'cond.npy') 
    opt.motion_dir = pjoin(opt.data_root, MOTION_DIR)
    opt.fbx_dir = pjoin(opt.data_root, FBXS_DIR)
    opt.points_dir = pjoin(opt.data_root, POINTS_DIR)
    opt.rig_dir = pjoin(opt.data_root, RIGS_DIR)
    opt.pose_dir = pjoin(opt.data_root, POSE_DIR)
    opt.joint_feats_dir = pjoin(opt.data_root, JOINT_FEATS_DIR)
    opt.max_motion_length = 40
    opt.max_joints = MAX_JOINTS
    opt.feature_len = FEATS_LEN
    opt.is_continue = False
    opt.device = device
    opt.max_path_len=MAX_PATH_LEN
    opt.fps=FPS
    opt.subsets_dict=OBJECT_SUBSETS_DICT
    return opt