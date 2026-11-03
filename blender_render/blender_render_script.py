"""
Blender-side script: imports one posed mesh (OBJ) and optionally its skeleton (GLB) into
``vips_viewer_overlay.blend`` and renders two views. Run by ``render_samples.py`` as

    blender --background vips_viewer_overlay.blend --python blender_render_script.py -- \
        --obj mesh.obj --skeleton skeleton.glb --out view1.png --out2 view2.png [--textured]

The blend file holds the camera, light, world, the ``ViPS_surface`` material used for
untextured meshes and a compositor that alpha-overs the skeleton view layer on top of
the body view layer.
"""

import argparse
import math
import sys

import bpy
import mathutils

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
parser = argparse.ArgumentParser()
parser.add_argument("--obj", default="", help="Posed mesh OBJ to render (optional)")
parser.add_argument("--skeleton", default="", help="Skeleton GLB from meshify_skeleton.py (optional)")
parser.add_argument("--out", required=True, help="Output PNG, default view")
parser.add_argument("--out2", default="", help="Output PNG, second view (optional)")
parser.add_argument("--textured", action="store_true",
                    help="The OBJ carries its own material; otherwise ViPS_surface is applied")
parser.add_argument("--view2_azimuth", type=float, default=100.0,
                    help="Azimuth offset of the second view in degrees")
args = parser.parse_args(argv)

scene = bpy.context.scene

# ------------------------------------------------------------------
# Keep the materials of the blend file through the orphan purge below
# ------------------------------------------------------------------
for mat_name in ("ViPS_surface", "FullyTransparent", "Dots Stroke"):
    mat = bpy.data.materials.get(mat_name)
    if mat:
        mat.use_fake_user = True

# ------------------------------------------------------------------
# Remove the placeholder meshes stored in the blend file
# ------------------------------------------------------------------
KEEP_OBJECTS = {"TransparencyOrb", "Camera", "Light", "world"}
for obj in [o for o in bpy.data.objects if o.type == "MESH" and o.name not in KEEP_OBJECTS]:
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def _import_and_collect(import_op, **kwargs):
    import_op(**kwargs)
    return [o for o in bpy.context.selected_objects if o.type == "MESH"]


def _move_to_collection(objs, collection):
    for obj in objs:
        if obj.name not in collection.objects:
            collection.objects.link(obj)
        if obj.name in scene.collection.objects:
            scene.collection.objects.unlink(obj)


def _flat_material(name, r, g, b):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = False
    mat.diffuse_color = (r, g, b, 1.0)
    mat.specular_intensity = 0.0
    mat.roughness = 1.0
    return mat


# ------------------------------------------------------------------
# Body and skeleton live in separate collections, rendered by separate
# view layers: layer 0 renders the body, layer 1 the skeleton overlay.
# ------------------------------------------------------------------
if len(scene.view_layers) < 2:
    scene.view_layers.new(name="Skeleton")

body_collection = bpy.data.collections.get("Body") or bpy.data.collections.new("Body")
skeleton_collection = bpy.data.collections.get("Skeleton") or bpy.data.collections.new("Skeleton")
for coll in (body_collection, skeleton_collection):
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)

# ------------------------------------------------------------------
# Import the posed mesh
# ------------------------------------------------------------------
if args.obj:
    body_objs = _import_and_collect(bpy.ops.wm.obj_import, filepath=args.obj)
    _move_to_collection(body_objs, body_collection)
    print(f"Imported OBJ: {args.obj} (textured={args.textured})")

    if not args.textured:
        vips_mat = bpy.data.materials.get("ViPS_surface")
        if vips_mat is None:
            raise RuntimeError("ViPS_surface material not found in blend file")
        if vips_mat.use_nodes:
            principled = next((n for n in vips_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            base_color = principled.inputs.get("Base Color") if principled else None
            if base_color is not None:
                for link in list(base_color.links):
                    vips_mat.node_tree.links.remove(link)
                base_color.default_value = (0.6, 0.6, 0.6, 1.0)
        for obj in body_objs:
            obj.data.materials.clear()
            obj.data.materials.append(vips_mat)

# ------------------------------------------------------------------
# Import the skeleton (no transform: it must stay aligned with the OBJ)
# ------------------------------------------------------------------
if args.skeleton:
    skel_objs = _import_and_collect(bpy.ops.import_scene.gltf, filepath=args.skeleton)
    _move_to_collection(skel_objs, skeleton_collection)

    # Flat colours without nodes so that lighting does not wash them out.
    red = _flat_material("skel_joints_red", 1.0, 0.0, 0.0)
    blue = _flat_material("skel_bones_blue", 0.0, 0.2, 1.0)
    for obj in skel_objs:
        name = obj.name.lower()
        if "meshify_joints" in name:
            obj.data.materials.clear()
            obj.data.materials.append(red)
        elif "meshify_bones" in name:
            obj.data.materials.clear()
            obj.data.materials.append(blue)

# ------------------------------------------------------------------
# View layer visibility
# ------------------------------------------------------------------
layer_0 = scene.view_layers[0].layer_collection.children.get("Skeleton")
if layer_0:
    layer_0.exclude = True
layer_1 = scene.view_layers[1].layer_collection.children.get("Body")
if layer_1:
    layer_1.exclude = True

# ------------------------------------------------------------------
# Fit the camera to the bounding box of the imported content
# ------------------------------------------------------------------
content_objs = [o for o in bpy.data.objects if o.type == "MESH" and o.name not in KEEP_OBJECTS]
if not content_objs:
    raise RuntimeError("Nothing to render: pass --obj and/or --skeleton")

corners = [obj.matrix_world @ mathutils.Vector(c) for obj in content_objs for c in obj.bound_box]
lo = mathutils.Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
hi = mathutils.Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
centre = (lo + hi) / 2
extent = max(hi - lo)

cam_obj = bpy.data.objects["Camera"]
# Distance at which half the extent fills 72% of the (horizontal) field of view
distance = (extent / 2) / math.tan(cam_obj.data.angle / 2) / 0.72

# Elevation and azimuth of the camera as saved in the blend file
orig_loc = mathutils.Vector((0.9869924783706665, -1.197472333908081, 0.5811938047409058))
elevation = math.asin(orig_loc.z / orig_loc.length)
orig_azimuth = math.degrees(math.atan2(orig_loc.y, orig_loc.x))


def place_camera(azimuth_deg):
    az = math.radians(azimuth_deg)
    offset = mathutils.Vector((
        distance * math.cos(elevation) * math.cos(az),
        distance * math.cos(elevation) * math.sin(az),
        distance * math.sin(elevation),
    ))
    cam_obj.location = centre + offset
    cam_obj.rotation_euler = (centre - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def render_to(path, azimuth_deg):
    place_camera(azimuth_deg)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


scene.render.image_settings.file_format = "PNG"
render_to(args.out, orig_azimuth)
if args.out2:
    render_to(args.out2, orig_azimuth + args.view2_azimuth)
