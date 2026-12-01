"""Neutral, sharp pictures of a model for the checks, on the computer's processor only. Usage: blender -b -P blender_shots.py -- MODEL.glb VIEWS.json OUT_DIR
VIEWS.json: {w, h, bg, views: [{name, dist (metres), az (product turned, degrees), elev (camera above it), fill (share of the frame's height it fills)}]}"""
import bpy, sys, math, json
import numpy as np
from mathutils import Vector
from pathlib import Path
a = sys.argv[sys.argv.index("--") + 1:]; job = json.loads(Path(a[1]).read_text()); out = Path(a[2]); out.mkdir(parents=True, exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0]); bpy.context.view_layer.update()
pts = []
for o in [o for o in bpy.data.objects if o.type == "MESH"]: c = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", c); M = np.array(o.matrix_world); pts.append(c.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
P = np.concatenate(pts); mid = (P.min(0) + P.max(0)) / 2; s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = 10; s.cycles.use_denoising = False; s.cycles.max_bounces = 4; s.render.resolution_x, s.render.resolution_y = job["w"], job["h"]; s.view_settings.view_transform = "Standard"; s.render.film_transparent = True; s.render.image_settings.color_mode = "RGBA"; s.cycles.filter_width = 1.0
w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .62
L = bpy.data.objects.new("l", bpy.data.lights.new("l", "SUN")); L.data.energy = 1.5; L.data.angle = .3; bpy.context.collection.objects.link(L); cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); bpy.context.collection.objects.link(cam); s.camera = cam; cam.data.sensor_fit = "VERTICAL"; cam.data.clip_start = .001
for v in job["views"]:
    A, E = math.radians(v.get("az", 0)), math.radians(v.get("elev", 0)); d = Vector((-math.sin(A) * math.cos(E), -math.cos(A) * math.cos(E), math.sin(E))); pos = Vector(mid) + d * v["dist"]; R = (-d).to_track_quat("-Z", "Y").to_matrix(); q = (P - np.array(pos)) @ np.array(R); up = np.abs(q[:, 1] / -q[:, 2]).max(); cam.data.angle_y = 2 * math.atan(up / v["fill"]); cam.location = pos; cam.rotation_euler = R.to_euler(); L.rotation_euler = (R @ Vector((.6, -.45, -1))).to_track_quat("-Z", "Y").to_euler(); f = out / f"{v['name']}.png"; s.render.filepath = str(f); bpy.ops.render.render(write_still=True)
