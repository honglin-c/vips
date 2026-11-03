import math
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpl_toolkits.mplot3d.axes3d as p3
import os 
from textwrap import wrap
from moviepy.editor import VideoClip
from moviepy.video.io.bindings import mplfig_to_npimage
from moviepy.editor import clips_array
from moviepy.editor import ImageSequenceClip
from os.path import join as pjoin

from pathlib import Path

import gc

matplotlib.use('Agg')  # Safe non-GUI backend

def list_cut_average(ll, intervals):
    if intervals == 1:
        return ll

    bins = math.ceil(len(ll) * 1.0 / intervals)
    ll_new = []
    for i in range(bins):
        l_low = intervals * i
        l_high = l_low + intervals
        l_high = l_high if l_high < len(ll) else len(ll)
        ll_new.append(np.mean(ll[l_low:l_high]))
    return ll_new

def plot_3d_motion(save_path, kinematic_tree, joints, title, dataset, figsize=(3, 3), fps=120, radius=3,
                   vis_mode='default', gt_frames=[]):
    matplotlib.use('Agg')

    title = '\n'.join(wrap(title, 20))

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        # print(title)
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)

    # (seq_len, joints_num, 3)
    data = joints.copy().reshape(len(joints), -1, 3)

    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    elif dataset == 'humanml':
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    colors_blue = ["#4D84AA", "#5B9965", "#61CEB9", "#34C1E2", "#80B79A"]  # GT color
    colors_orange = ["#DD5A37", "#D69E00", "#B75A39", "#FF6D00", "#DDB50E"]  # Generation color
    colors = colors_orange
    if vis_mode == 'upper_body':  # lower body taken fixed to input motion
        colors[0] = colors_blue[0]
        colors[1] = colors_blue[1]
    elif vis_mode == 'gt':
        colors = colors_blue
    
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]

    def update(index):
        # sometimes index is equal to n_frames/fps due to floating point issues. in such case, we duplicate the last frame
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])

        used_colors = colors_blue if index in gt_frames else colors
        for i, (chain, color) in enumerate(zip(kinematic_tree, used_colors)):
            if i < 5:
                linewidth = 4.0
            else:
                linewidth = 2.0
            ax.plot3D(data[index, chain, 0], data[index, chain, 1], data[index, chain, 2], linewidth=linewidth,
                      color=color)

        plt.axis('off')
        ax.set_axis_off()
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

        # Hide grid lines
        ax.grid(False)

        # Hide axes ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])


        return mplfig_to_npimage(fig)

    ani = VideoClip(update)
    
    plt.close()
    return ani

def get_general_skeleton_3d_motion(parents, joints, title, dataset, figsize=(7, 7), fps=120, radius=5, face_joints = [], fc = None):
    matplotlib.use('Agg')

    title = '\n'.join(wrap(title, 20))

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        # print(title)
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)


    data = joints.copy().reshape(len(joints), -1, 3)
    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    # elif dataset in ['truebones']: 
    #     data *= 0.2
    elif dataset in ['humanml', 'truebones', 'humanml_mat']:
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]


    def update(index):
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])
        for joint, parent in enumerate(parents[1:], start=1):
            ax.plot3D(data[index, [joint, parent], 0], data[index, [joint, parent], 1], data[index, [joint, parent], 2], color='red', solid_capstyle='round')
            if joint in face_joints:
                ax.scatter(data[index, joint, 0], data[index, joint, 1], data[index,joint, 2], color='blue', marker='o')
            if fc is not None and joint in fc[index]:
                ax.scatter(data[index, joint, 0], data[index, joint, 1], data[index,joint, 2], color='green', marker='o')
        
        plt.axis('off')
        ax.set_axis_off()
        ax.set_xlabel('X', fontsize=20)
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        	
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

        
        return mplfig_to_npimage(fig)

    ani = VideoClip(update)

    plt.close()
    return ani 

def plot_general_skeleton_correspondance(parents, joint2color, n_colors, joints, title, dataset, figsize=(7, 7), fps=120, radius=5):
    matplotlib.use('Agg')
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i) for i in np.linspace(0, 1, n_colors)]

    title = '\n'.join(wrap(title, 20))

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        # print(title)
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)


    data = joints.copy().reshape(len(joints), -1, 3)
    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    # elif dataset in ['truebones']: 
    #     data *= 0.2
    elif dataset in ['humanml', 'truebones', 'humanml_mat']:
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]


    def update(index):
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=90, azim=-90)
        ax.dist = 7.5
        # plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
        #              MAXS[2] - trajec[index, 1])
        for joint, parent in enumerate(parents[1:], start=1):
            color = colors[joint2color[index][joint]]
            ax.plot3D(data[index, [joint, parent], 0], data[index, [joint, parent], 1], data[index, [joint, parent], 2], color=color, solid_capstyle='round', linewidth=3.0)

        
        plt.axis('off')
        ax.set_axis_off()
        ax.set_xlabel('X', fontsize=20)
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        	
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

        
        return mplfig_to_npimage(fig)

    ani = VideoClip(update)

    plt.close()
    return ani 

def plot_general_skeleton_kmeans(parents, centroid_indices, k, joints, title, dataset, figsize=(7, 7), fps=120, radius=5):
    matplotlib.use('Agg')
    cmap = plt.get_cmap('tab20')
    colors = [cmap(i) for i in np.linspace(0, 1, k)]
    n_frames=len(centroid_indices)
    title = '\n'.join(wrap(title, 20))

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)
        ax2.bar(range(n_frames), height=1, color=[colors[centroid_indices[i]] for i in range(len(joints))], width=1, align='edge', edgecolor="none")                   
        ax2.set_xticks(range(0, n_frames, n_frames//5))
        ax2.yaxis.set_visible(False)
        ax2.axis('off')

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)


    data = joints.copy().reshape(len(joints), -1, 3)
    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    # elif dataset in ['truebones']: 
    #     data *= 0.2
    elif dataset in ['humanml', 'truebones', 'humanml_mat']:
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(nrows=20, ncols=1)
    plt.tight_layout()
    ax = fig.add_subplot(gs[3:-1], projection='3d')  # animation
    ax2 = fig.add_subplot(gs[1])  # color bar
    #ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]


    def update(index):
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])
        for joint, parent in enumerate(parents[1:], start=1):
            color = colors[centroid_indices[index]]
            ax.plot3D(data[index, [joint, parent], 0], data[index, [joint, parent], 1], data[index, [joint, parent], 2], color=color, solid_capstyle='round', linewidth=3.0)

        
        plt.axis('off')
        ax.set_axis_off()
        ax.set_xlabel('X', fontsize=20)
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        	
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        # indicate time marker on colorbar
        if index > 0:
            ax2.axvline(x=index-1, color=colors[centroid_indices[index]],  ymax=1)  # delete previous time marker
        ax2.axvline(x=index, color='black', ymax=1)  # draw time marker

        
        return mplfig_to_npimage(fig)

    ani = VideoClip(update)

    plt.close()
    return ani 

def plot_general_skeleton_pca(parents, pca_results, joints, title, dataset, figsize=(7, 7), fps=120, radius=5):
    matplotlib.use('Agg')
    cmap = plt.get_cmap('tab20')

    title = '\n'.join(wrap(title, 20))

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        # print(title)
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)


    data = joints.copy().reshape(len(joints), -1, 3)
    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    # elif dataset in ['truebones']: 
    #     data *= 0.2
    elif dataset in ['humanml', 'truebones', 'humanml_mat']:
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]


    def update(index):
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])
        for joint, parent in enumerate(parents[1:], start=1):
            color = pca_results[index]
            ax.plot3D(data[index, [joint, parent], 0], data[index, [joint, parent], 1], data[index, [joint, parent], 2], color=color, solid_capstyle='round')

        
        plt.axis('off')
        ax.set_axis_off()
        ax.set_xlabel('X', fontsize=20)
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        	
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

        
        return mplfig_to_npimage(fig)

    ani = VideoClip(update)

    plt.close()
    return ani 

def save_multiple_samples(out_path, file_name,  animations, fps, max_frames):
    sample_save_path = os.path.join(out_path, file_name)
    print(f'saving {file_name}')

    clips = clips_array(animations)
    clips.duration = max_frames/fps
    
    # import time
    # start = time.time()
    clips.write_videofile(sample_save_path, fps=fps, threads=4, logger=None)
    # print(f'duration = {time.time()-start}')
    
    for clip in clips.clips: 
        # close internal clips. Does nothing but better use in case one day it will do something
        clip.close()
    clips.close()  # important
    
def save_sample(out_path, file_name, animation, fps, max_frames):
    sample_save_path = os.path.join(out_path, file_name)
    print(f'saving {file_name}')
    animation.duration = max_frames/fps
    animation.write_videofile(sample_save_path, fps=fps, threads=4, logger=None)
    animation.close()

def plot_general_skeleton_3d_motion(save_path, parents, joints, title, dataset="truebones", figsize=(7, 7), fps=120, radius=5, face_joints = [], fc = None):
    ani = get_general_skeleton_3d_motion(parents, joints, title, dataset, figsize, fps, radius, face_joints, fc)
    path = Path(save_path)
    out_dir = path.parent
    fname = path.name
    save_sample(out_dir, fname, ani, fps, len(joints))
    
    
# ============================ Below are for the poses generated during sampling ============================
def plot_general_skeleton_3d_pose(save_path, parents, joints, title, dataset="truebones", figsize=(7, 7), fps=120, radius=5, face_joints = [], fc = None):
    """
    Save a PNG of a SINGLE pose (no rest pose).
    positions: (J,3) or (T,J,3). If 3D, use frame_idx (default 0).
    parents: list with parents[0] == -1
    face_joints: iterable of joint ids to mark blue
    fc: iterable of joint ids to mark green (e.g., selected/visible)
    """
    matplotlib.use('Agg')

    title = '\n'.join(wrap(title, 20))
    
    # fix change-in-place issues for joints
    joints = joints.copy()

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        # print(title)
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)


    joints = np.asarray(joints)
    if joints.ndim == 2:  # (J, 3)
        data = joints[None, :, :]  # add time dimension (1, J, 3)
    else:
        data = joints
    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    # elif dataset in ['truebones']: 
    #     data *= 0.2
    elif dataset in ['humanml', 'truebones', 'humanml_mat']:
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]


    def update(index):
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])
        for joint, parent in enumerate(parents[1:], start=1):
            ax.plot3D(data[index, [joint, parent], 0], data[index, [joint, parent], 1], data[index, [joint, parent], 2], color='red', solid_capstyle='round')
            if joint in face_joints:
                ax.scatter(data[index, joint, 0], data[index, joint, 1], data[index,joint, 2], color='blue', marker='o')
            if fc is not None and joint in fc[index]:
                ax.scatter(data[index, joint, 0], data[index, joint, 1], data[index,joint, 2], color='green', marker='o')
        
        plt.axis('off')
        ax.set_axis_off()
        ax.set_xlabel('X', fontsize=20)
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        	
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

        
        return mplfig_to_npimage(fig)

    update(0)  # only one frame
    path = Path(save_path)
    out_dir = path.parent
    fname = path.name
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    plt.savefig(os.path.join(out_dir, fname), bbox_inches='tight', dpi=300)
    plt.close()


import open3d as o3d
import numpy as np
import os

def plot_mesh(vertices, faces, save_path, title="Mesh", width=720, height=720):
    try:
        # Create and rotate mesh
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        mesh.compute_vertex_normals()

        # Bounding box for camera framing
        bbox = mesh.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        extent = np.linalg.norm(bbox.get_extent())
        
        # Slightly skewed camera position: front-right-above
        cam_offset = np.array([0.4, 0.05, 0.5])  # right, slightly down, and above
        cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * extent
        cam_pos = center + cam_offset

        # Set up renderer
        renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
        scene = renderer.scene
        scene.set_background([1, 1, 1, 1])  # RGBA → fully transparent

        # Material
        mesh_mat = o3d.visualization.rendering.MaterialRecord()
        mesh_mat.shader = "defaultLit"
        mesh_mat.base_color = [0.4, 0.6, 1.0, 1.0]  # RGBA → light blue

        scene.add_geometry("mesh", mesh, mesh_mat)

        # Camera setup
        scene.camera.look_at(center, cam_pos, [0, 1, 0])
        
        scene.scene.set_sun_light(
            direction=[-0.5, -0.866, -0.5],
            intensity=100000,
            color=[1, 1, 1]
        )
        scene.scene.enable_sun_light(True)
        scene.scene.set_indirect_light_intensity(50000)

        # Render and save
        img = renderer.render_to_image()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        o3d.io.write_image(save_path, img, 9)
        print(f"[Render] Saved mesh to: {save_path}")

    except Exception as e:
        print(f"[ERROR] plot_mesh failed for {save_path}: {e}")
        fallback_path = os.path.splitext(save_path)[0] + "_fallback.ply"
        o3d.io.write_triangle_mesh(fallback_path, mesh)
        print(f"[Fallback] Saved mesh to: {fallback_path}")
        

def _make_xyz_axis(origin=np.zeros(3), axis_length=0.1):
    """Create a small XYZ axis LineSet at a given origin."""
    points = np.array([
        origin,
        origin + np.array([axis_length, 0, 0]),  # X
        origin + np.array([0, axis_length, 0]),  # Y
        origin + np.array([0, 0, axis_length])   # Z
    ])
    lines = np.array([[0, 1], [0, 2], [0, 3]])
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # RGB = XYZ
    axis = o3d.geometry.LineSet()
    axis.points = o3d.utility.Vector3dVector(points)
    axis.lines = o3d.utility.Vector2iVector(lines)
    axis.colors = o3d.utility.Vector3dVector(colors)
    return axis


# ----------------------------
# plotting textured meshes (for generated poses during sampling)

import os
import gc
from pathlib import Path
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image, ImageDraw, ImageFont


def _load_glb_trimesh_vertices(glb_path: str) -> np.ndarray:
    """
    Return GLB vertices in TRIMESH vertex order.
    """
    m = trimesh.load(str(glb_path), force="scene", process=False, maintain_order=True)
    if isinstance(m, trimesh.Scene):
        geoms = [g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"No trimesh geometry in scene: {glb_path}")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(m, trimesh.Trimesh):
        mesh = m
    else:
        raise ValueError(f"Unsupported trimesh type: {type(m)} for {glb_path}")
    return np.asarray(mesh.vertices, dtype=np.float64)


def _get_meshinfo_material(model, mesh_info):
    mat_idx = None
    for attr in ("material_idx", "material_index", "material_id"):
        if hasattr(mesh_info, attr):
            try:
                mat_idx = int(getattr(mesh_info, attr))
                break
            except Exception:
                pass

    if mat_idx is not None and 0 <= mat_idx < len(model.materials):
        return model.materials[mat_idx]
    if len(model.materials) > 0:
        return model.materials[0]

    m = o3d.visualization.rendering.MaterialRecord()
    m.shader = "defaultLit"
    try:
        m.base_color = [1, 1, 1, 1]
    except Exception:
        pass
    return m


def _build_nn_perm(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """
    For each src point, return nearest neighbor index into tgt_pts.
    src_pts: (Ns,3)
    tgt_pts: (Nt,3)
    returns: perm (Ns,)
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(tgt_pts)
    kdt = o3d.geometry.KDTreeFlann(pcd)

    perm = np.empty((src_pts.shape[0],), dtype=np.int64)
    for i in range(src_pts.shape[0]):
        _, idxs, _ = kdt.search_knn_vector_3d(src_pts[i], 1)
        perm[i] = int(idxs[0])
    return perm


# class _DonorCache:
#     """
#     Cache donor TriangleModel + material + Open3D->trimesh vertex mapping per mesh_path.
#     """
#     def __init__(self):
#         self._cache = {}

#     def get(self, mesh_path: str):
#         mesh_path = str(mesh_path)
#         if mesh_path in self._cache:
#             return self._cache[mesh_path]

#         mp = Path(mesh_path)
#         if not mp.is_file():
#             raise FileNotFoundError(mesh_path)

#         model = o3d.io.read_triangle_model(str(mp))
#         if len(model.meshes) == 0:
#             raise RuntimeError(f"read_triangle_model returned 0 meshes: {mesh_path}")

#         mi = model.meshes[0]
#         donor_mesh = mi.mesh
#         donor_mat = _get_meshinfo_material(model, mi)

#         V_o3d = np.asarray(donor_mesh.vertices, dtype=np.float64)
#         V_tri = _load_glb_trimesh_vertices(mesh_path)
        
#         # if V_o3d.shape[0] != V_tri.shape[0]:
#         #     raise ValueError(
#         #         f"Vertex count mismatch Open3D vs trimesh for {mesh_path}: {V_o3d.shape[0]} vs {V_tri.shape[0]}"
#         #     )

#         perm_o3d_to_tri = _build_nn_perm(V_o3d, V_tri)

#         self._cache[mesh_path] = (donor_mesh, donor_mat, perm_o3d_to_tri, V_tri.shape[0])
#         return self._cache[mesh_path]

def _load_obj_keep_position_vertices(obj_path: str):
    """
    Load OBJ while keeping the original position-vertex list (the 'v' lines).
    This avoids Open3D's vertex-splitting behavior (UV seams / normals) that can
    inflate vertex counts (e.g., 3785 -> 17086).

    Returns:
      V: (Nv, 3) float64
      F: (Nf, 3) int64               (0-based position vertex indices)
      tri_uvs: (3*Nf, 2) float64|None  per-triangle-vertex UVs for Open3D
    """
    V = []
    VT = []
    F = []
    F_vt = []

    def _parse_face_token(tok: str):
        # tok formats: v, v/vt, v//vn, v/vt/vn
        parts = tok.split("/")
        vi = int(parts[0])
        vti = int(parts[1]) if len(parts) >= 2 and parts[1] != "" else None
        return vi, vti

    def _fix_index(i: int, n: int) -> int:
        # OBJ indices: 1-based; negative indices are relative to end
        return (i - 1) if i > 0 else (n + i)

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            line = line.strip()
            if not line:
                continue

            if line.startswith("v "):
                parts = line.split()
                # v x y z
                V.append([float(parts[1]), float(parts[2]), float(parts[3])])

            elif line.startswith("vt "):
                parts = line.split()
                # vt u v [w]
                VT.append([float(parts[1]), float(parts[2])])

            elif line.startswith("f "):
                toks = line.split()[1:]
                parsed = [_parse_face_token(t) for t in toks]

                # fan triangulate polygons
                for i in range(1, len(parsed) - 1):
                    tri = [parsed[0], parsed[i], parsed[i + 1]]

                    vis = []
                    vtis = []
                    for vi, vti in tri:
                        vis.append(_fix_index(vi, len(V)))
                        if vti is None:
                            vtis.append(None)
                        else:
                            vtis.append(_fix_index(vti, len(VT)))

                    F.append(vis)
                    F_vt.append(vtis)

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)

    if len(VT) == 0:
        tri_uvs = None
    else:
        VT = np.asarray(VT, dtype=np.float64)
        uv_list = []
        for vtis in F_vt:
            for vti in vtis:
                if vti is None or vti < 0 or vti >= len(VT):
                    uv_list.append([0.0, 0.0])
                else:
                    uv_list.append(VT[vti].tolist())
        tri_uvs = np.asarray(uv_list, dtype=np.float64)

    return V, F, tri_uvs


def _build_o3d_mesh_with_uv(V: np.ndarray, F: np.ndarray, tri_uvs: None):
    """
    Build an Open3D TriangleMesh from position vertices + faces.
    Optionally attach per-triangle-vertex UVs for texturing.
    """
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(V.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(F.astype(np.int32))

    # normals for shading
    mesh.compute_vertex_normals()

    if tri_uvs is not None:
        # Open3D expects triangle_uvs length == 3 * num_triangles
        mesh.triangle_uvs = o3d.utility.Vector2dVector(tri_uvs.astype(np.float64))

    return mesh


class _DonorCache:
    """
    Cache donor TriangleMesh + material + Open3D->tri vertex mapping per mesh_path.

    Key behavior:
    - For .glb/.gltf: keep existing logic (Open3D mesh vs trimesh vertex list)
    - For .obj: DO NOT trust Open3D's vertex count (it may split vertices on seams).
      Instead:
        * Use read_triangle_model() only to obtain materials/textures
        * Parse OBJ ourselves to keep original 'v' vertex count
        * Build an Open3D TriangleMesh from (V,F,UV)
        * Use identity mapping (Open3D verts == parsed verts)
    """
    def __init__(self):
        self._cache = {}

    def get(self, mesh_path: str):
        mesh_path = str(mesh_path)
        if mesh_path in self._cache:
            return self._cache[mesh_path]

        mp = Path(mesh_path)
        if not mp.is_file():
            raise FileNotFoundError(mesh_path)

        ext = mp.suffix.lower()

        # We still load the model to get materials/textures consistently.
        model = o3d.io.read_triangle_model(str(mp))
        if len(model.meshes) == 0:
            raise RuntimeError(f"read_triangle_model returned 0 meshes: {mesh_path}")

        mi = model.meshes[0]
        donor_mat = _get_meshinfo_material(model, mi)

        if ext == ".obj":
            # Geometry: keep original position vertices (e.g., 3785).
            V_tri, F_tri, tri_uvs = _load_obj_keep_position_vertices(str(mp))
            donor_mesh = _build_o3d_mesh_with_uv(V_tri, F_tri, tri_uvs)

            # Since donor_mesh was built from V_tri directly, vertex identity is 1:1.
            perm_o3d_to_tri = np.arange(V_tri.shape[0], dtype=np.int64)

            self._cache[mesh_path] = (donor_mesh, donor_mat, perm_o3d_to_tri, V_tri.shape[0])
            return self._cache[mesh_path]

        # Default path: glb/gltf (and anything else you previously supported)
        donor_mesh = mi.mesh
        V_o3d = np.asarray(donor_mesh.vertices, dtype=np.float64)

        # Your existing function (despite the name) that loads the "trimesh vertex list"
        V_tri = _load_glb_trimesh_vertices(mesh_path).astype(np.float64)

        if V_o3d.shape[0] != V_tri.shape[0]:
            raise ValueError(
                f"Vertex count mismatch Open3D vs trimesh for {mesh_path}: "
                f"{V_o3d.shape[0]} vs {V_tri.shape[0]}"
            )

        perm_o3d_to_tri = _build_nn_perm(V_o3d, V_tri)

        self._cache[mesh_path] = (donor_mesh, donor_mat, perm_o3d_to_tri, V_tri.shape[0])
        return self._cache[mesh_path]


_DONOR_CACHE = _DonorCache()

def plot_textured_mesh_only(
    *,
    vertices_trimesh_order: np.ndarray,  # NPZ vertices (trimesh order)
    mesh_path: str,                      # donor GLB (for UV/material)
    save_path: str,
    title: str = "Textured Mesh",
    width: int = 720,
    height: int = 720,
    brightness: float = 1.4,            # NEW: >1.0 makes the render slightly brighter
):
    """
    Renders textured mesh ONLY (no skeleton), writing save_path.

    Assumes vertices_trimesh_order are in the SAME vertex order as trimesh loads the GLB.
    We remap into Open3D TriangleModel vertex order using a cached Open3D->trimesh mapping.
    """
    import os, gc
    import numpy as np
    import open3d as o3d
    from PIL import Image, ImageDraw, ImageFont

    vertices_trimesh_order = np.asarray(vertices_trimesh_order, dtype=np.float64)
    mesh_path = str(mesh_path)

    donor_mesh, donor_mat, perm_o3d_to_tri, tri_V = _DONOR_CACHE.get(mesh_path)

    if vertices_trimesh_order.shape[0] != tri_V:
        raise ValueError(f"NPZ V={vertices_trimesh_order.shape[0]} but trimesh GLB V={tri_V} for {mesh_path}")

    # remap into Open3D order
    V_o3d_new = vertices_trimesh_order[perm_o3d_to_tri]

    # clone donor and overwrite ONLY vertices
    mesh = o3d.geometry.TriangleMesh(donor_mesh)
    mesh.vertices = o3d.utility.Vector3dVector(V_o3d_new)
    mesh.compute_vertex_normals()

    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = float(np.linalg.norm(bbox.get_extent()))
    cam_offset = np.array([0.4, 0.05, 0.5], dtype=np.float64)
    cam_offset = cam_offset / (np.linalg.norm(cam_offset) + 1e-12) * 1.01 * extent
    cam_pos = center + cam_offset

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])

    # --- lighting (slightly brighter) ---
    # Keep your original lighting, but scale up intensities a bit.
    # brightness=1.12 means ~12% brighter.
    b = float(brightness)
    if b <= 0:
        b = 1.0

    sun_intensity = 100000 * b
    indirect_intensity = 50000 * b

    scene.scene.set_sun_light(
        direction=[-0.5, -0.866, -0.5],
        intensity=sun_intensity,
        color=[1, 1, 1],
    )
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(indirect_intensity)

    scene.add_geometry("mesh", mesh, donor_mat)
    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img_o3d = renderer.render_to_image()

    tmp = save_path + "_raw.png"
    o3d.io.write_image(tmp, img_o3d, 9)

    img = Image.open(tmp)

    # Optional: a tiny post-brighten to compensate for tone mapping differences.
    # This is mild and only kicks in if brightness > 1.
    if b > 1.0:
        try:
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(img).enhance(1.0 + (b - 1.0) * 0.35)
        except Exception:
            pass

    draw = ImageDraw.Draw(img)
    W, _H = img.size
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except Exception:
        font = ImageFont.load_default()

    try:
        bbox_t = draw.textbbox((0, 0), title, font=font)
        text_w = bbox_t[2] - bbox_t[0]
    except Exception:
        text_w, _ = font.getsize(title)

    draw.text(((W - text_w) / 2, 10), title, fill=(0, 0, 0), font=font)
    img.save(save_path)
    os.remove(tmp)

    try:
        renderer.release_resources()
    except AttributeError:
        try:
            renderer.scene.clear_geometry()
        except Exception:
            pass
        del renderer
    gc.collect()

import gc
import matplotlib.cm as cm

# ===========================================================
#  Single Mesh + Skeleton
# ===========================================================
def plot_mesh_with_skeleton(vertices, faces, joints, parents, save_path, title="Mesh with Skeleton", width=720, height=720, mesh_color=[0.4, 0.6, 1.0, 0.6]):
    # fix change-in-place issues for joints
    joints = joints.copy()
    
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()

    # Skeleton lines
    skeleton_lines = np.array([[p, j] for j, p in enumerate(parents) if p >= 0])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(joints)
    line_set.lines = o3d.utility.Vector2iVector(skeleton_lines)
    line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in skeleton_lines])

    # ---- Joint colors by order ----
    cmap = cm.get_cmap('viridis')
    n_joints = len(joints)
    colors = [cmap(i / max(1, n_joints - 1))[:3] for i in range(n_joints)]

    # ---- Joint spheres ----
    bbox = mesh.get_axis_aligned_bounding_box()
    extent = np.linalg.norm(bbox.get_extent())
    sphere_radius = 0.01 * extent
    joint_spheres = []
    for i, joint in enumerate(joints):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        s.translate(joint)
        s.paint_uniform_color(colors[i])
        joint_spheres.append(s)

    # Camera setup
    center = bbox.get_center()
    cam_offset = np.array([0.4, 0.05, 0.5])
    cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * extent
    cam_pos = center + cam_offset

    # Renderer
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5], intensity=100000, color=[1, 1, 1])
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(50000)

    # Mesh material
    mesh_mat = o3d.visualization.rendering.MaterialRecord()
    mesh_mat.shader = "defaultLitTransparency"
    mesh_mat.base_color = mesh_color
    mesh_mat.base_roughness = 0.5
    scene.add_geometry("mesh", mesh, mesh_mat)

    # Skeleton material
    skel_mat = o3d.visualization.rendering.MaterialRecord()
    skel_mat.shader = "unlitLine"
    skel_mat.line_width = 2.0
    scene.add_geometry("skeleton", line_set, skel_mat)

    # Joints
    joint_mat = o3d.visualization.rendering.MaterialRecord()
    joint_mat.shader = "defaultUnlit"
    joint_mat.base_color = [1.0, 0.0, 0.0, 1.0]
    for i, s in enumerate(joint_spheres):
        scene.add_geometry(f"joint_{i}", s, joint_mat)

    # Axis in bottom-right corner
    bbox_min, bbox_max = bbox.get_min_bound(), bbox.get_max_bound()
    corner_origin = bbox_min + np.array([0.8, 0.05, 0.8]) * (bbox_max - bbox_min)
    axis_length = 0.08 * np.linalg.norm(bbox_max - bbox_min)
    axis = _make_xyz_axis(corner_origin, axis_length)
    axis_mat = o3d.visualization.rendering.MaterialRecord()
    axis_mat.shader = "unlitLine"
    scene.add_geometry("axis", axis, axis_mat)

    # Camera
    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img_o3d = renderer.render_to_image()

    # Save raw render temporarily
    temp_path = save_path + "_raw.png"
    o3d.io.write_image(temp_path, img_o3d, 9)

    # ---- ✨ Add title using PIL ----
    img = Image.open(temp_path)
    draw = ImageDraw.Draw(img)
    W, H = img.size

    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except:
        font = ImageFont.load_default()

    # --- Cross-version text size ---
    try:
        # Pillow ≥ 8.0 (recommended)
        bbox = draw.textbbox((0, 0), title, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:
        # Pillow < 8.0 fallback
        text_w, text_h = font.getsize(title)
    draw.text(((W - text_w) / 2, 10), title, fill=(0, 0, 0), font=font)

    img.save(save_path)
    os.remove(temp_path)

    print(f"[Render] Saved mesh+skeleton+axis with title to: {save_path}")
    
    # --- 🔧 cleanup (version-safe) ---
    try:
        # Newer versions (0.18+)
        renderer.release_resources()
    except AttributeError:
        # Older versions: manually clear scene and delete
        if hasattr(renderer, "scene"):
            try:
                renderer.scene.clear_geometry()
            except Exception:
                pass
        del renderer

    gc.collect()


# ===========================================================
#  Multiple Meshes + Skeletons overlapped in one scene
# ===========================================================
def plot_mesh_with_skeleton_multiple(
    entries,
    save_path,
    title="Multi Mesh with Skeleton",
    width=720,
    height=720,
    cam_offset_dir=None,
):
    """
    Render several (vertices, faces, joints, parents) entries overlapping in one scene.

    Parameters
    ----------
    entries : list of dict with keys:
        vertices   : (V, 3) float32
        faces      : (F, 3) int64
        joints     : (J, 3) float32  – already root-relative or world-space
        parents    : (J,)   int64
        mesh_color : list[float, float, float, float]  (RGBA, each 0-1)
        label      : str  (used for geometry names, must be unique)
    save_path : str
    title : str
    width, height : int
    cam_offset_dir : (3,) array or None  – camera offset direction; default [0.4, 0.05, 0.5]
    """
    import gc as _gc

    if cam_offset_dir is None:
        cam_offset_dir = np.array([0.4, 0.05, 0.5], dtype=np.float64)
    cam_offset_dir = np.asarray(cam_offset_dir, dtype=np.float64)
    cam_offset_dir = cam_offset_dir / (np.linalg.norm(cam_offset_dir) + 1e-12)

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5], intensity=100000, color=[1, 1, 1])
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(50000)

    # Used to compute a shared camera from the union bounding box.
    all_verts = []
    all_joints_list = []

    for idx, entry in enumerate(entries):
        verts = np.asarray(entry["vertices"], dtype=np.float32)
        faces = np.asarray(entry["faces"], dtype=np.int64)
        joints = np.asarray(entry["joints"], dtype=np.float32).copy()
        parents = np.asarray(entry["parents"], dtype=np.int64)
        mesh_color = list(entry.get("mesh_color", [0.5, 0.5, 0.5, 0.35]))
        label = str(entry.get("label", f"entry_{idx}"))

        all_verts.append(verts)
        all_joints_list.append(joints)

        # Mesh
        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(verts)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(faces)
        mesh_o3d.compute_vertex_normals()

        mesh_mat = o3d.visualization.rendering.MaterialRecord()
        mesh_mat.shader = "defaultLitTransparency"
        mesh_mat.base_color = mesh_color
        mesh_mat.base_roughness = 0.5
        scene.add_geometry(f"mesh_{label}", mesh_o3d, mesh_mat)

        # Skeleton lines
        skeleton_lines = [[p, j] for j, p in enumerate(parents) if p >= 0]
        if skeleton_lines:
            skel_color = mesh_color[:3]  # use same hue as mesh, fully opaque
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(joints)
            line_set.lines = o3d.utility.Vector2iVector(np.array(skeleton_lines, dtype=np.int32))
            line_set.colors = o3d.utility.Vector3dVector([skel_color for _ in skeleton_lines])
            skel_mat = o3d.visualization.rendering.MaterialRecord()
            skel_mat.shader = "unlitLine"
            skel_mat.line_width = 3.0
            scene.add_geometry(f"skel_{label}", line_set, skel_mat)

        # Joint spheres – sized relative to this mesh's bbox
        bbox_i = mesh_o3d.get_axis_aligned_bounding_box()
        extent_i = np.linalg.norm(bbox_i.get_extent())
        sphere_radius = 0.012 * extent_i
        joint_mat = o3d.visualization.rendering.MaterialRecord()
        joint_mat.shader = "defaultUnlit"
        joint_mat.base_color = [min(1.0, mesh_color[0] * 1.2),
                                 min(1.0, mesh_color[1] * 1.2),
                                 min(1.0, mesh_color[2] * 1.2), 1.0]
        for ji, jpos in enumerate(joints):
            s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
            s.translate(jpos)
            s.paint_uniform_color(joint_mat.base_color[:3])
            scene.add_geometry(f"joint_{label}_{ji}", s, joint_mat)

    # Shared camera from union bounding box
    all_verts_cat = np.concatenate(all_verts, axis=0)
    v_min = all_verts_cat.min(axis=0)
    v_max = all_verts_cat.max(axis=0)
    center = ((v_min + v_max) / 2.0).astype(np.float64)
    extent = float(np.linalg.norm(v_max - v_min))
    cam_pos = center + cam_offset_dir * 1.05 * extent

    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    img_o3d = renderer.render_to_image()

    temp_path = save_path + "_raw.png"
    o3d.io.write_image(temp_path, img_o3d, 9)

    img = Image.open(temp_path)
    draw = ImageDraw.Draw(img)
    W, H = img.size
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    try:
        tb = draw.textbbox((0, 0), title, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
    except Exception:
        tw, th = font.getsize(title)
    draw.text(((W - tw) / 2, 8), title, fill=(0, 0, 0), font=font)
    img.save(save_path)
    os.remove(temp_path)

    print(f"[Render] Saved multi-mesh overlay to: {save_path}")

    try:
        renderer.release_resources()
    except AttributeError:
        if hasattr(renderer, "scene"):
            try:
                renderer.scene.clear_geometry()
            except Exception:
                pass
        del renderer
    _gc.collect()


# ===========================================================
#  Two Meshes + Skeleton
# ===========================================================
def plot_two_meshes_with_skeleton(vertices1, faces1, joints, parents, vertices2, faces2, save_path, title="Two Meshes with Skeleton", width=720, height=720):
    # fix change-in-place issues for joints
    joints = joints.copy()
    
    def _is_valid(v):
        return (
            isinstance(v, np.ndarray)
            and v.ndim == 2
            and v.shape[1] == 3
            and v.shape[0] > 0
            and np.isfinite(v).all()
        )

    def _fix_degenerate(v):
        if not _is_valid(v):
            return None
        extent = v.max(axis=0) - v.min(axis=0)
        if np.linalg.norm(extent) < 1e-8:
            # All points identical → perturb slightly
            v = v + np.random.normal(scale=1e-4, size=v.shape)
        return v

    # ---- Sanitize inputs ----
    vertices1 = _fix_degenerate(vertices1)
    vertices2 = _fix_degenerate(vertices2)
    joints = _fix_degenerate(joints)
    if vertices1 is None or vertices2 is None or joints is None:
        print(f"[WARN] Skipping invalid visualization at {save_path}")
        return
    
    mesh1 = o3d.geometry.TriangleMesh()
    mesh1.vertices = o3d.utility.Vector3dVector(vertices1.astype(np.float64))
    mesh1.triangles = o3d.utility.Vector3iVector(faces1.astype(np.int32))
    mesh1.compute_vertex_normals()

    mesh2 = o3d.geometry.TriangleMesh()
    mesh2.vertices = o3d.utility.Vector3dVector(vertices2.astype(np.float64))
    mesh2.triangles = o3d.utility.Vector3iVector(faces2.astype(np.int32))
    mesh2.compute_vertex_normals()

    skeleton_lines = np.array([[p, j] for j, p in enumerate(parents) if p >= 0])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(joints.astype(np.float64))
    line_set.lines = o3d.utility.Vector2iVector(skeleton_lines)
    line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in skeleton_lines])

    # ---- Joint spheres (colored by order) ----
    cmap = cm.get_cmap('viridis')
    n_joints = len(joints)
    joint_colors = [cmap(i / max(1, n_joints - 1))[:3] for i in range(n_joints)]

    all_verts = np.vstack([vertices1, vertices2])
    bbox_all = o3d.geometry.AxisAlignedBoundingBox.create_from_points(
        o3d.utility.Vector3dVector(all_verts)
    )
    extent = np.linalg.norm(bbox_all.get_extent())
    sphere_radius = 0.01 * extent

    joint_spheres = []
    for i, joint in enumerate(joints):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        s.translate(joint)
        s.paint_uniform_color(joint_colors[i])
        joint_spheres.append(s)

    center = joints.mean(axis=0)
    total_extent = np.linalg.norm(all_verts.max(axis=0) - all_verts.min(axis=0))
    cam_offset = np.array([0.4, 0.05, 0.5])
    cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * total_extent
    cam_pos = center + cam_offset

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5], intensity=100000, color=[1, 1, 1])
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(50000)

    # Mesh materials
    mat1 = o3d.visualization.rendering.MaterialRecord()
    mat1.shader = "defaultLitTransparency"
    mat1.base_color = [0.4, 0.6, 1.0, 0.6]
    scene.add_geometry("mesh1", mesh1, mat1)

    mat2 = o3d.visualization.rendering.MaterialRecord()
    mat2.shader = "defaultLitTransparency"
    mat2.base_color = [1.0, 0.5, 0.0, 0.6]
    scene.add_geometry("mesh2", mesh2, mat2)

    # Skeleton + joints
    skel_mat = o3d.visualization.rendering.MaterialRecord()
    skel_mat.shader = "unlitLine"
    skel_mat.line_width = 2.0
    scene.add_geometry("skeleton", line_set, skel_mat)

    joint_mat = o3d.visualization.rendering.MaterialRecord()
    joint_mat.shader = "defaultUnlit"
    joint_mat.base_color = [1.0, 0.0, 0.0, 1.0]
    for i, s in enumerate(joint_spheres):
        scene.add_geometry(f"joint_{i}", s, joint_mat)

    # Axis at bottom-right corner of bounding box
    bbox_min, bbox_max = bbox_all.get_min_bound(), bbox_all.get_max_bound()
    corner_origin = bbox_min + np.array([0.8, 0.05, 0.8]) * (bbox_max - bbox_min)
    axis_length = 0.08 * np.linalg.norm(bbox_max - bbox_min)
    axis = _make_xyz_axis(corner_origin, axis_length)
    axis_mat = o3d.visualization.rendering.MaterialRecord()
    axis_mat.shader = "unlitLine"
    scene.add_geometry("axis", axis, axis_mat)

    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img = renderer.render_to_image()
    o3d.io.write_image(save_path, img, 9)
    print(f"[Render] Saved two-mesh+axis visualization to: {save_path}")
    
    # --- 🔧 cleanup (version-safe) ---
    try:
        # Newer versions (0.18+)
        renderer.release_resources()
    except AttributeError:
        # Older versions: manually clear scene and delete
        if hasattr(renderer, "scene"):
            try:
                renderer.scene.clear_geometry()
                renderer.scene.clear_lights()
            except Exception:
                pass
        del renderer

    gc.collect()
    


from os.path import join as pjoin, dirname
from PIL import Image, ImageDraw, ImageFont

def plot_weight_influence_animation_with_skeleton(
    vertices, faces, joints, parents, skinning_weights,
    save_path, 
    width=720, height=720, fps=10,
    make_video=True
):
    """
    Visualize skinning weights per joint as an animation.
    Each frame:
      • colors mesh by signed weight (red = positive, blue = negative, black ~ zero)
      • mesh semi-transparent
      • skeleton drawn, active joint in green
      • text: 'Joint idx = X'
    """

    import os
    from os.path import dirname, join as pjoin
    import numpy as np
    import open3d as o3d
    from PIL import Image, ImageDraw, ImageFont
    from moviepy.editor import ImageSequenceClip

    # Handle batch dim if needed
    if skinning_weights.ndim == 3:
        skinning_weights = skinning_weights[0]

    V, J = skinning_weights.shape
    save_dir = dirname(save_path)
    save_name = os.path.splitext(os.path.basename(save_path))[0]
    frame_dir = pjoin(save_dir, save_name + "_frames")
    os.makedirs(frame_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Base mesh and skeleton setup
    # ------------------------------------------------------------------
    mesh_base = o3d.geometry.TriangleMesh()
    mesh_base.vertices = o3d.utility.Vector3dVector(vertices)
    mesh_base.triangles = o3d.utility.Vector3iVector(faces)
    mesh_base.compute_vertex_normals()

    skeleton_lines = np.array([[p, j] for j, p in enumerate(parents) if p >= 0])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(joints)
    line_set.lines = o3d.utility.Vector2iVector(skeleton_lines)
    line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in skeleton_lines])

    # Joint spheres
    bbox = mesh_base.get_axis_aligned_bounding_box()
    sphere_radius = 0.005 * np.linalg.norm(bbox.get_extent())
    joint_spheres = []
    for j in joints:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
        s.translate(j)
        s.paint_uniform_color([1, 0, 0])
        joint_spheres.append(s)

    # ------------------------------------------------------------------
    # Camera setup
    # ------------------------------------------------------------------
    center = bbox.get_center()
    extent = np.linalg.norm(bbox.get_extent())
    cam_offset = np.array([0.4, 0.05, 0.5])
    cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * extent
    cam_pos = center + cam_offset

    # ------------------------------------------------------------------
    # Renderer setup
    # ------------------------------------------------------------------
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5],
                              intensity=100000, color=[1, 1, 1])
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(50000)

    skel_mat = o3d.visualization.rendering.MaterialRecord()
    skel_mat.shader = "unlitLine"
    skel_mat.line_width = 2.0
    scene.camera.look_at(center, cam_pos, [0, 1, 0])

    frame_paths = []

    # ------------------------------------------------------------------
    # Per-joint visualization
    # ------------------------------------------------------------------
    for j_idx in range(J):
        # --------- NEW: signed red/blue colors ----------
        w = skinning_weights[:, j_idx]        # (V,)

        colors = np.zeros((len(w), 3), dtype=np.float32)

        pos_mask = w > 0
        neg_mask = w < 0
        # -------------- normalize positive values --------------
        if np.any(pos_mask):
            w_pos = w[pos_mask]
            w_pos_norm = (w_pos - w_pos.min()) / (w_pos.max() - w_pos.min() + 1e-8)
            colors[pos_mask, 0] = w_pos_norm   # red channel
        # -------------- normalize negative values --------------
        if np.any(neg_mask):
            w_neg = -w[neg_mask]   # take magnitude of negative
            w_neg_norm = (w_neg - w_neg.min()) / (w_neg.max() - w_neg.min() + 1e-8)
            colors[neg_mask, 1] = w_neg_norm   # green channel

        # ------------------------------------------------

        # Build colored mesh
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh_base.vertices))
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh_base.triangles))
        mesh.vertex_normals = o3d.utility.Vector3dVector(np.asarray(mesh_base.vertex_normals))
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

        # Transparent material (unchanged)
        mesh_mat = o3d.visualization.rendering.MaterialRecord()
        mesh_mat.shader = "defaultLitTransparency"
        mesh_mat.base_color = [1.0, 1.0, 1.0, 0.6]
        mesh_mat.base_roughness = 0.4

        # Clear and add objects
        scene.clear_geometry()
        scene.add_geometry("mesh", mesh, mesh_mat)
        scene.add_geometry("skeleton", line_set, skel_mat)

        # ---------------------------------------------------------
        # Bright joint visualization (UNLIT + vertex colors)
        # ---------------------------------------------------------
        for i, center in enumerate(joints):

            # ACTIVE JOINT = bright blue + bigger
            if i == j_idx:
                sphere = o3d.geometry.TriangleMesh.create_sphere(
                    radius=sphere_radius * 2.5
                )
                sphere.translate(center)
                sphere.paint_uniform_color([0.0, 0.45, 1.0])   # bright vivid blue

                mat = o3d.visualization.rendering.MaterialRecord()
                mat.shader = "defaultUnlit" 
                # IMPORTANT: vertex colors must be enabled
                mat.base_color = [1, 1, 1, 1]  
                mat.point_size = 5.0

                scene.add_geometry(f"joint_{i}", sphere, mat)

            # INACTIVE JOINTS = light red + smaller
            else:
                sphere = o3d.geometry.TriangleMesh.create_sphere(
                    radius=sphere_radius * 1.2
                )
                sphere.translate(center)
                sphere.paint_uniform_color([1.0, 0.3, 0.3])   # bright light red

                mat = o3d.visualization.rendering.MaterialRecord()
                mat.shader = "defaultUnlit"
                mat.base_color = [1, 1, 1, 1]  

                scene.add_geometry(f"joint_{i}", sphere, mat)

        # Render image
        img = renderer.render_to_image()
        frame_path = pjoin(frame_dir, f"frame_{j_idx:03d}.png")
        o3d.io.write_image(frame_path, img, 9)

        # --------------------------------------------------------------
        # Overlay text (joint index)
        # --------------------------------------------------------------
        img_pil = Image.open(frame_path).convert("RGB")
        draw = ImageDraw.Draw(img_pil)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=22)
        except:
            font = ImageFont.load_default()

        text = f"Joint idx: {j_idx} (RED=+, GREEN=-)"
        if hasattr(draw, "textbbox"):
            tb = draw.textbbox((0, 0), text, font=font)
            text_w, text_h = tb[2] - tb[0], tb[3] - tb[1]
        else:
            text_w, text_h = draw.textsize(text, font=font)
        x = (img_pil.width - text_w) // 2
        y = 10
        draw.text((x, y), text, fill=(0, 0, 0), font=font)
        img_pil.save(frame_path)

        frame_paths.append(frame_path)
        print(f"[Render] Frame {j_idx+1}/{J} → {frame_path}")

    # ------------------------------------------------------------------
    # Combine frames into video
    # ------------------------------------------------------------------
    if make_video and len(frame_paths) > 1:
        clip = ImageSequenceClip(frame_paths, fps=fps)
        clip.write_videofile(save_path, codec="libx264",
                             audio=False, verbose=False, logger=None)
        print(f"✅ Saved animation: {save_path}")
    else:
        print("⚠️ Only one frame — skipping video export.")

    print("✅ All frames rendered.")

# def plot_weight_influence_animation_with_skeleton(
#     vertices, faces, joints, parents, skinning_weights,
#     save_path, 
#     width=720, height=720, fps=10,
#     make_video=True
# ):
#     """
#     Visualize skinning weights per joint as an animation.
#     Each frame:
#       • colors mesh by |weight| magnitude (red=strong, blue=weak)
#       • makes mesh semi-transparent
#       • shows skeleton and highlights the active joint in green
#       • adds text at top: 'Joint idx = X'
#     """

#     # Handle batch dim if needed
#     if skinning_weights.ndim == 3:
#         skinning_weights = skinning_weights[0]

#     V, J = skinning_weights.shape
#     save_dir = dirname(save_path)
#     save_name = os.path.splitext(os.path.basename(save_path))[0]
#     frame_dir = pjoin(save_dir, save_name + "_frames")
#     os.makedirs(frame_dir, exist_ok=True)

#     # ------------------------------------------------------------------
#     # Base mesh and skeleton setup
#     # ------------------------------------------------------------------
#     mesh_base = o3d.geometry.TriangleMesh()
#     mesh_base.vertices = o3d.utility.Vector3dVector(vertices)
#     mesh_base.triangles = o3d.utility.Vector3iVector(faces)
#     mesh_base.compute_vertex_normals()

#     skeleton_lines = np.array([[p, j] for j, p in enumerate(parents) if p >= 0])
#     line_set = o3d.geometry.LineSet()
#     line_set.points = o3d.utility.Vector3dVector(joints)
#     line_set.lines = o3d.utility.Vector2iVector(skeleton_lines)
#     line_set.colors = o3d.utility.Vector3dVector([[1, 0, 0] for _ in skeleton_lines])

#     # Joint spheres
#     bbox = mesh_base.get_axis_aligned_bounding_box()
#     sphere_radius = 0.01 * np.linalg.norm(bbox.get_extent())
#     joint_spheres = []
#     for j in joints:
#         s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
#         s.translate(j)
#         s.paint_uniform_color([1, 0, 0])
#         joint_spheres.append(s)

#     # ------------------------------------------------------------------
#     # Camera setup
#     # ------------------------------------------------------------------
#     center = bbox.get_center()
#     extent = np.linalg.norm(bbox.get_extent())
#     cam_offset = np.array([0.4, 0.05, 0.5])
#     cam_offset = cam_offset / np.linalg.norm(cam_offset) * 1.01 * extent
#     cam_pos = center + cam_offset

#     # ------------------------------------------------------------------
#     # Renderer setup
#     # ------------------------------------------------------------------
#     renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
#     scene = renderer.scene
#     scene.set_background([1, 1, 1, 1])
#     scene.scene.set_sun_light(direction=[-0.5, -0.866, -0.5],
#                               intensity=100000, color=[1, 1, 1])
#     scene.scene.enable_sun_light(True)
#     scene.scene.set_indirect_light_intensity(50000)

#     skel_mat = o3d.visualization.rendering.MaterialRecord()
#     skel_mat.shader = "unlitLine"
#     skel_mat.line_width = 2.0
#     scene.camera.look_at(center, cam_pos, [0, 1, 0])

#     frame_paths = []

#     # ------------------------------------------------------------------
#     # Per-joint visualization
#     # ------------------------------------------------------------------
#     for j_idx in range(J):
#         w = np.abs(skinning_weights[:, j_idx])  # magnitude of influence
#         w_norm = (w - w.min()) / (w.max() - w.min() + 1e-8)

#         # red = high, blue = low
#         colors = np.stack([w_norm, np.zeros_like(w_norm), 1 - w_norm], axis=1)

#         # Build colored mesh
#         mesh = o3d.geometry.TriangleMesh()
#         mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh_base.vertices))
#         mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh_base.triangles))
#         mesh.vertex_normals = o3d.utility.Vector3dVector(np.asarray(mesh_base.vertex_normals))
#         mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

#         # Transparent material
#         mesh_mat = o3d.visualization.rendering.MaterialRecord()
#         mesh_mat.shader = "defaultLitTransparency"
#         mesh_mat.base_color = [1.0, 1.0, 1.0, 0.6]
#         mesh_mat.base_roughness = 0.4

#         # Clear and add objects
#         scene.clear_geometry()
#         scene.add_geometry("mesh", mesh, mesh_mat)
#         scene.add_geometry("skeleton", line_set, skel_mat)

#         # Add joint spheres (green for active)
#         for i, s in enumerate(joint_spheres):
#             mat = o3d.visualization.rendering.MaterialRecord()
#             mat.shader = "defaultUnlit"
#             mat.base_color = [0, 1, 0, 1] if i == j_idx else [1, 0, 0, 1]
#             scene.add_geometry(f"joint_{i}", s, mat)

#         # Render image
#         img = renderer.render_to_image()
#         frame_path = pjoin(frame_dir, f"frame_{j_idx:03d}.png")
#         o3d.io.write_image(frame_path, img, 9)

#         # --------------------------------------------------------------
#         # Overlay text (joint index)
#         # --------------------------------------------------------------
#         img_pil = Image.open(frame_path).convert("RGB")
#         draw = ImageDraw.Draw(img_pil)
#         try:
#             font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=22)
#         except:
#             font = ImageFont.load_default()

#         text = f"Joint idx: {j_idx}"
#         if hasattr(draw, "textbbox"):
#             bbox = draw.textbbox((0, 0), text, font=font)
#             text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
#         else:
#             text_w, text_h = draw.textsize(text, font=font)
#         x = (img_pil.width - text_w) // 2
#         y = 10
#         draw.text((x, y), text, fill=(0, 180, 0), font=font)
#         img_pil.save(frame_path)

#         frame_paths.append(frame_path)
#         print(f"[Render] Frame {j_idx+1}/{J} → {frame_path}")

#     # ------------------------------------------------------------------
#     # Combine frames into video
#     # ------------------------------------------------------------------
#     if make_video and len(frame_paths) > 1:
#         clip = ImageSequenceClip(frame_paths, fps=fps)
#         clip.write_videofile(save_path, codec="libx264",
#                              audio=False, verbose=False, logger=None)
#         print(f"✅ Saved animation: {save_path}")
#     else:
#         print("⚠️ Only one frame — skipping video export.")

#     print("✅ All frames rendered.")