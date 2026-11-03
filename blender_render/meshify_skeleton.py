#!/usr/bin/env python3
"""
Convert a skeleton (joint positions + parent indices) into a mesh: joints become
spheres, bones become cylinders. The result is a GLB with two parts named
``meshify_joints`` and ``meshify_bones`` that the Blender script colours separately.

    python meshify_skeleton.py sample_mesh_#0.npz -o skeleton.glb
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh


def create_sphere(center, radius=0.01, subdivisions=2):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    sphere.apply_translation(center)
    return sphere


def create_cylinder(start, end, radius=0.005, sections=8):
    """Cylinder of the given radius from start to end, or None if the two coincide."""
    direction = end - start
    length = np.linalg.norm(direction)
    if length < 1e-6:
        return None

    cylinder = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)

    z_axis = np.array([0.0, 0.0, 1.0])
    direction = direction / length
    rotation_axis = np.cross(z_axis, direction)
    axis_norm = np.linalg.norm(rotation_axis)
    if axis_norm > 1e-6:
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        cylinder.apply_transform(
            trimesh.transformations.rotation_matrix(angle, rotation_axis / axis_norm, point=[0, 0, 0])
        )
    elif direction[2] < 0:
        cylinder.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1.0, 0.0, 0.0]))

    cylinder.apply_translation((start + end) / 2)
    return cylinder


def _color_mesh(mesh, rgba):
    r, g, b, a = [c / 255.0 for c in rgba]
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[r, g, b, a], emissiveFactor=[r, g, b], roughnessFactor=0.8, metallicFactor=0.0,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    return mesh


def joints_to_mesh(joints, parents, joint_radius=0.01, bone_radius=0.005):
    """
    Build a trimesh.Scene with red joint spheres (``meshify_joints``) and blue bone
    cylinders (``meshify_bones``).

    Args:
        joints: (J, 3) joint positions
        parents: (J,) parent index per joint, -1 for the root
    """
    spheres = [create_sphere(p, radius=joint_radius) for p in joints]
    cylinders = []
    for i, parent_idx in enumerate(parents):
        if parent_idx >= 0:
            cylinder = create_cylinder(joints[parent_idx], joints[i], radius=bone_radius)
            if cylinder is not None:
                cylinders.append(cylinder)

    RED = [220, 30, 30, 255]
    BLUE = [30, 80, 220, 255]
    scene = trimesh.Scene()
    scene.add_geometry(_color_mesh(trimesh.util.concatenate(spheres), RED), node_name="meshify_joints")
    if cylinders:
        scene.add_geometry(_color_mesh(trimesh.util.concatenate(cylinders), BLUE), node_name="meshify_bones")
    return scene


def meshify_skeleton(input_file, output_file=None, joint_radius=0.01, bone_radius=0.005):
    """Read ``joints`` and ``parents`` from an NPZ and export the skeleton mesh as GLB."""
    with np.load(input_file) as data:
        joints = np.asarray(data["joints"], dtype=np.float64)
        parents = np.asarray(data["parents"], dtype=np.int64)

    output_file = Path(output_file) if output_file is not None else Path(input_file).with_suffix(".glb")
    scene = joints_to_mesh(joints, parents, joint_radius=joint_radius, bone_radius=bone_radius)
    scene.export(output_file)
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Convert skeleton joints to a GLB mesh")
    parser.add_argument("input_file", type=str, help="NPZ file with 'joints' (J,3) and 'parents' (J,)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output GLB path (default: input path with .glb extension)")
    parser.add_argument("--joint-radius", type=float, default=0.01, help="Radius of joint spheres")
    parser.add_argument("--bone-radius", type=float, default=0.005, help="Radius of bone cylinders")
    args = parser.parse_args()
    out = meshify_skeleton(args.input_file, args.output, joint_radius=args.joint_radius, bone_radius=args.bone_radius)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
