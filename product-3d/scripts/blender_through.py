"""A see-through part lying on a white card with black stripes, seen from above, processor only. The card alone is rendered too. Usage: blender -b -P blender_through.py -- MODEL.glb OUT.png [samples]"""
import bpy, sys, math, json, struct
import numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; smp = int(a[2]) if len(a) > 2 else 64; bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0])
b = open(a[0], "rb").read(); J = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]]); ext = {m["name"]: m.get("extensions", {}) for m in J.get("materials", [])}
for m in bpy.data.materials:                                                              # the importer's absorption is paler than what a viewer shows, so it is set again from the file
    v = ext.get(m.name, {}).get("KHR_materials_volume"); nt = m.node_tree
    if not v or not nt: continue
    sg = [-math.log(max(c, .001)) / v["attenuationDistance"] for c in v["attenuationColor"]]; n = nt.nodes.new("ShaderNodeVolumeAbsorption"); n.inputs["Color"].default_value = (*[1 - q / max(sg) for q in sg], 1); n.inputs["Density"].default_value = max(sg); o = next(x for x in nt.nodes if x.type == "OUTPUT_MATERIAL"); nt.links.new(n.outputs[0], o.inputs["Volume"])
O = [o for o in bpy.data.objects if o.type == "MESH"]; P = np.array([o.matrix_world @ Vector(c) for o in O for c in o.bound_box]); lo, hi = P.min(0), P.max(0); L, W = hi[0] - lo[0], hi[1] - lo[1]; c = (lo + hi) / 2
m = bpy.data.materials.new("card"); m.use_nodes = True; nt = m.node_tree; t = nt.nodes.new("ShaderNodeTexImage"); im = bpy.data.images.new("s", 1024, 1024); px = np.ones((1024, 1024, 4), np.float32); px[..., :3] = .86; x = (np.arange(1024) // 32) % 2 == 1; px[:, x, :3] = .03; im.pixels.foreach_set(px.ravel()); t.image = im; nt.links.new(t.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"]); nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = .8
bpy.ops.mesh.primitive_plane_add(size=L * 4, location=(c[0], c[1], lo[2] - W * .02)); bpy.context.object.data.materials.append(m)
s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = smp; s.cycles.use_denoising = True; s.cycles.transmission_bounces = 16; s.cycles.seed = 1; s.render.resolution_x, s.render.resolution_y = 1000, 600; s.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); bpy.context.collection.objects.link(cam); s.camera = cam; cam.data.lens = 120; cam.data.clip_start = .0005; cam.location = (c[0], c[1], c[2] + L * 4.4); s.render.filepath = a[1]; bpy.ops.render.render(write_still=True)
for o in O: o.hide_render = True
s.render.filepath = a[1].replace(".png", "_card.png"); bpy.ops.render.render(write_still=True)
