"""Makes the set of deliberately broken models, one per fault, and the good ones they were broken from. Usage: blender -b -P broken.py -- OUT_DIR"""
import bpy, bmesh, sys, math
import numpy as np
from mathutils import Vector
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--") + 1]); out.mkdir(parents=True, exist_ok=True)

def fresh(): bpy.ops.wm.read_factory_settings(use_empty=True)
def put(name, bm, mat=None, smooth=0):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); me.materials.append(mat or paint())
    if smooth: me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); me.set_sharp_from_angle(angle=math.radians(smooth))
    return o
def paint(name="paint", px=None, alpha=False):
    m = bpy.data.materials.new(name); m.use_nodes = True
    if px is not None:
        h, w = px.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True); im.pixels.foreach_set(px.astype(np.float32).ravel()); im.pack(); t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = im; b = m.node_tree.nodes["Principled BSDF"]; m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if alpha: m.node_tree.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    return m
def stripes(w=1024, h=512, join=True):
    """A printed label; with join=False its two ends don't meet in the same colour."""
    px = np.ones((h, w, 4), np.float32); x = np.arange(w); px[:, :, 0] = .35; px[:, :, 1] = .5; px[:, :, 2] = .4
    if not join: px[:, :, :3] = np.linspace(.2, .8, w)[None, :, None]
    for k in range(6): px[h // 3:h // 2, 120 + k * 110:160 + k * 110, :3] = .95
    return px
def lathe(pr, n=96, uv=False):
    bm = bmesh.new(); rows = [[bm.verts.new((r * math.sin(2 * math.pi * j / n) / 100, -r * math.cos(2 * math.pi * j / n) / 100, z / 100)) for j in range(n)] if r > 0 else [bm.verts.new((0, 0, z / 100))] for r, z in pr]
    for A, B in zip(rows[:-1], rows[1:]):
        for j in range(n):
            q = [A[j % len(A)], A[(j + 1) % len(A)], B[(j + 1) % len(B)], B[j % len(B)]]; s = list(dict.fromkeys(q))
            if len(s) > 2: bm.faces.new(s)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if uv:
        L = bm.loops.layers.uv.new(); z = [p[1] for p in pr]
        for f in bm.faces:
            c = math.atan2(f.calc_center_median().x, -f.calc_center_median().y)
            for l in f.loops: v = l.vert.co; a = math.atan2(v.x, -v.y) if v.xy.length > 1e-7 else c; a += 2 * math.pi * round((c - a) / (2 * math.pi)); l[L].uv = ((a / (2 * math.pi)) % 1 if False else a / (2 * math.pi), (v.z * 100 - min(z)) / (max(z) - min(z)))
    return bm
CUP = [(0, 0), (2.5, 0), (2.9, .3), (3, 1), (3, 6), (2.95, 6.1), (2.8, 6), (2.8, 1.1), (2.6, .5), (0, .4)]
LID = [(0, 6.9), (3.0, 6.9), (3.0, 6.13), (2.7, 6.13), (2.7, 6.5), (0, 6.5)]
CAN = [(0, 0), (2.8, 0), (3, .2), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (3, 5.8), (2.8, 6), (0, 6)]
def cup(): return put("cup", lathe(CUP), smooth=40)
def lid(dz=0, dr=0): return put("lid", lathe([(r + (dr if r > 0 else 0), z + dz) for r, z in LID]), smooth=40)
def can(px=None, **k): return put("can", lathe(CAN, uv=True), paint("label", stripes() if px is None else px, **k), smooth=40)
def edit(o, fn): bm = bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table(); fn(bm); bm.to_mesh(o.data); bm.free(); o.data.update()
def near(bm, p, r): return [f for f in bm.faces if (f.calc_center_median() * 100 - Vector(p)).length < r]
def save(n): bpy.ops.export_scene.gltf(filepath=str(out / f"{n}.glb"), export_format="GLB", export_yup=True)
def plate(hole):
    c = bpy.data.curves.new("c", "CURVE"); c.dimensions = "2D"; c.fill_mode = "BOTH"; c.extrude = .001
    for ring in [[(-.03, -.01), (.03, -.01), (.03, .01), (-.03, .01)]] + ([[(.02 + .004 * math.cos(t), .004 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False)]] if hole else []):
        s = c.splines.new("POLY"); s.points.add(len(ring) - 1); s.use_cyclic_u = True
        for q, (x, y) in zip(s.points, ring): q.co = (x, y, 0, 1)
    o = bpy.data.objects.new("plate", c); bpy.context.collection.objects.link(o); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o); bpy.data.objects.remove(o); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); o = put("plate", bm); o.data.polygons.foreach_set("use_smooth", [False] * len(o.data.polygons)); return o

CASES = {}
def case(f): CASES[f.__name__] = f; return f
@case
def good_cup(): cup()
@case
def good_cup_and_lid(): cup(); lid()
@case
def good_can(): can()
@case
def good_plate(): plate(False)
@case
def good_plate_with_its_hole(): plate(True)
# holes
@case
def hole_in_one_wall(): edit(can(), lambda bm: bmesh.ops.delete(bm, geom=near(bm, (0, -3, 2.5), .6), context="FACES"))          # one wall only: the far wall is seen through it
@case
def pinhole(): edit(can(), lambda bm: bmesh.ops.delete(bm, geom=[min(bm.faces, key=lambda f: (f.calc_center_median() * 100 - Vector((0, -3, 2.5))).length)], context="FACES"))
@case
def missing_floor(): edit(cup(), lambda bm: bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z * 100 < .02], context="FACES"))
@case
def split_seam():                                                                           # a long slit: the two sides of a join drawn apart
    def f(bm): e = [e for e in bm.edges if all(abs(v.co.x) < 1e-6 and v.co.y < -.02 and .01 < v.co.z < .05 for v in e.verts)]; bmesh.ops.split_edges(bm, edges=e); [setattr(v.co, "x", v.co.x + .0002) for v in bm.verts if any(x in v.link_edges for x in e)]
    edit(can(), f)
@case
def flipped_faces(): edit(can(), lambda bm: [f.normal_flip() for f in near(bm, (0, -3, 2.5), .7)])
@case
def inside_out(): edit(cup(), lambda bm: [f.normal_flip() for f in bm.faces])
@case
def tunnel_through(): plate(True)
@case
def lid_gap():                                                                              # a lid held off its cup by a gap
    cup(); lid(dz=.25)
@case
def clear_patch(): px = stripes(); px[180:260, 480:560, 3] = 0; can(px, alpha=True)
# the rest
@case
def dark_slits():
    o = cup(); me = o.data; N = np.array([n.vector[:] for n in me.corner_normals]); k = 0
    for f in me.polygons:
        if f.center.z < .0055 and f.normal.z > .9 and f.index % 5 == 0:
            for l in f.loop_indices: N[l] = (1, 0, 0)
    me.normals_split_custom_set(N.tolist())
@case
def streaky_flat():                                                                         # a flat plate shaded as if it were part of its rounded edge
    o = plate(True); o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); o.data.normals_split_custom_set([(n.vector + Vector((0, 0, .0)) + Vector((.45 * (1 if i % 2 else -1), 0, 0))).normalized()[:] for i, n in enumerate(o.data.corner_normals)])
@case
def needle_kink():
    def f(bm):
        for k in range(6): a = -.8 + k * .3; p = lambda z, r: (r * math.sin(a) / 100, -r * math.cos(a) / 100, z / 100); x = [bm.verts.new(p(1.2, 3)), bm.verts.new(p(4.8, 3)), bm.verts.new(p(3, 3.04))]; d = bm.verts.new(((r := 2.96) * math.sin(a + .004) / 100, -r * math.cos(a + .004) / 100, .03)); [bm.faces.new(t) for t in ((x[0], x[1], x[2]), (x[1], x[0], d), (x[2], x[1], d), (x[0], x[2], d))]
    edit(cup(), f)
@case
def flicker_two_parts(): cup(); put("sleeve", lathe([(3.0005, 2), (3.0005, 5), (2.9, 5), (2.9, 2), (3.0005, 2)]), smooth=40)
@case
def flicker_itself():
    def f(bm): g = bmesh.ops.duplicate(bm, geom=near(bm, (0, -3, 3), 1.6)); [setattr(v, "co", v.co * 1.0002) for v in g["geom"] if isinstance(v, bmesh.types.BMVert)]
    edit(cup(), f)
@case
def crumb():
    def f(bm): bmesh.ops.create_cube(bm, size=.0002); [setattr(v, "co", v.co + Vector((.02, -.02, .07))) for v in bm.verts[-8:]]
    edit(cup(), f)
@case
def floating_part(): cup(); lid(dz=1.5)
@case
def colour_step_at_join(): can(stripes(join=False))
@case
def smeared_print():
    o = can(); u = o.data.uv_layers.active.data
    for f in o.data.polygons:
        if -.5 < math.atan2(f.center.x, -f.center.y) < .5:
            for l in f.loop_indices: v = o.data.vertices[o.data.loops[l].vertex_index].co; u[l].uv = (.12 + v.z * .15, .41 + v.x * .02)
@case
def mirrored_print():
    o = can(); u = o.data.uv_layers.active.data
    for d in u: d.uv[0] = 1 - d.uv[0]
@case
def thick_clear_wall():
    m = paint("clear"); b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Transmission Weight"].default_value = 1; put("cup", lathe(CUP), m, smooth=40); put("print", lathe([(3.004, 2), (3.012, 2), (3.012, 4), (3.004, 4), (3.004, 2)]), smooth=40)
for n, f in CASES.items(): fresh(); f(); save(n)
import json, struct                                                                          # what the exporter leaves out of clear plastic
p = out / "thick_clear_wall.glb"; b = p.read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); r = b[20 + n:]
for m in j["materials"]:
    if m["name"] == "clear": m.setdefault("extensions", {}).update(KHR_materials_transmission=dict(transmissionFactor=1), KHR_materials_volume=dict(thicknessFactor=.0017))
s = json.dumps(j).encode(); s += b" " * (-len(s) % 4); p.write_bytes(struct.pack("<III", 0x46546C67, 2, 20 + len(s) + len(r)) + struct.pack("<II", len(s), 0x4E4F534A) + s + r)
