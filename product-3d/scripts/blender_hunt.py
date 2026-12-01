"""Artifact hunt on any finished .glb, on the Mac's processor only. Every part is made solid, the background is magenta and lining parts are red, then the model is photographed from
47 directions, above and below: magenta inside the outline = a hole, red = lining showing from outside, blue = the back of a part that has no back (a gap). Usage:
blender -b -P blender_hunt.py -- MODEL.glb OUT_DIR [lining parts, comma separated] [one-sided parts, comma separated]"""
import bpy, sys, math, json
import numpy as np
from mathutils import Vector
from pathlib import Path
a = sys.argv[sys.argv.index("--") + 1:]; glb, out, inner = a[0], Path(a[1]), set(filter(None, (a[2] if len(a) > 2 else "").split(","))); out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=glb)
def flat(n, c):
    m = bpy.data.materials.new(n); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); e = nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (*c, 1); o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs[0], o.inputs[0]); return m
oneside = set(filter(None, (a[3] if len(a) > 3 else "").split(",")))                     # parts whose back must never be seen: their back is blue
def two(n):
    m = flat(n, (0, 1, 0)); nt = m.node_tree; e = [x for x in nt.nodes if x.type == "EMISSION"][0]; g = nt.nodes.new("ShaderNodeNewGeometry"); x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.inputs[6].default_value, x.inputs[7].default_value = (0, 1, 0, 1), (0, 0, 1, 1); nt.links.new(g.outputs["Backfacing"], x.inputs[0]); nt.links.new(x.outputs[2], e.inputs[0]); return m
solid, lining, front = flat("solid", (0, 1, 0)), flat("lining", (1, 0, 0)), two("front"); P = []
for o in [o for o in bpy.data.objects if o.type == "MESH"]:
    o.data.materials.clear(); o.data.materials.append(lining if o.name.split(".")[0] in inner else front if o.name.split(".")[0] in oneside else solid); P += [o.matrix_world @ Vector(c) for c in o.bound_box]
lo, hi = np.min(P, 0), np.max(P, 0); tgt = Vector((lo + hi) / 2); R = float(np.linalg.norm(hi - lo))
s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = 1; s.cycles.use_denoising = False; s.cycles.pixel_filter_type = "BOX"; s.render.filter_size = .01; s.render.resolution_x = s.render.resolution_y = 1400; s.view_settings.view_transform = "Raw"; s.render.image_settings.file_format = "PNG"; s.render.dither_intensity = 0
w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (1, 0, 1, 1)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); bpy.context.collection.objects.link(cam); s.camera = cam; cam.data.type = "ORTHO"; cam.data.ortho_scale = R * 1.02; names = []
for el, n in ((0, 8), (22, 8), (48, 6), (70, 3), (89, 1), (-25, 8), (-50, 8), (-75, 4), (-89, 1)):
    for i in range(n):
        az = 360 / n * i; A, E = math.radians(az), math.radians(el); d = Vector((math.sin(A) * math.cos(E), -math.cos(A) * math.cos(E), math.sin(E))); cam.location = tgt + d * R * 2; cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); f = f"el{el}_az{az:.0f}.png"; names.append(f); s.render.filepath = str(out / f); bpy.ops.render.render(write_still=True)
(out / "views.json").write_text(json.dumps(dict(views=names, cm_per_px=R * 1.02 * 100 / 1400)))
