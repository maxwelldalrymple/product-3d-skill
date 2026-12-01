"""Builds one model from parts.json (lathed solids, extruded plates, other .glb files placed many times), writes model.glb and the check views, processor only.
Units cm, x right, y up, z forward. Usage: blender -b -P blender_parts.py -- OUT_DIR [samples]"""
import bpy, bmesh, sys, math, json
import numpy as np
from mathutils import Vector, Matrix
from pathlib import Path
a = sys.argv[sys.argv.index("--") + 1:]; out = Path(a[0]); smp = int(a[1]) if len(a) > 1 else 32; J = json.loads((out / "parts.json").read_text()); bpy.ops.wm.read_factory_settings(use_empty=True); mats = {}
def put(o): bpy.context.collection.objects.link(o); return o
def mat(n):
    if n in mats: return mats[n]
    s = J["materials"][n]; m = bpy.data.materials.new(n); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = s.get("rough", .5); b.inputs["IOR"].default_value = s.get("ior", 1.46)
    b.inputs["Base Color"].default_value = (*s.get("color", (1, 1, 1)), 1); b.inputs["Transmission Weight"].default_value = s.get("through", 0); b.inputs["Coat Weight"].default_value = s.get("coat", 0); b.inputs["Metallic"].default_value = s.get("metal", 0); b.inputs["Anisotropic"].default_value = s.get("aniso", 0); b.inputs["Anisotropic Rotation"].default_value = .25 if s.get("aniso") else 0
    if s.get("texture"): t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(str(out / s["texture"])); t.image.pack(); t.extension = "EXTEND"; nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    if s.get("tint"):                                                                      # coloured all the way through: light darkens with the distance it travels
        v = nt.nodes.new("ShaderNodeVolumeAbsorption"); sg = [-math.log(max(c, .001)) * 100 / s["tint_cm"] for c in s["tint"]]; v.inputs["Color"].default_value = (*[1 - q / max(sg) for q in sg], 1); v.inputs["Density"].default_value = max(sg); nt.links.new(v.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    m.use_backface_culling = False; mats[n] = m; return m
B = lambda p: Vector((p[0] / 100, -p[2] / 100, p[1] / 100))
for p in J["parts"]:
    if p["kind"] == "lathe":                                                               # a closed profile turned round the y axis
        pr = np.array(p["profile"], float); n = p.get("sides", 160); V = [B((r * math.sin(2 * math.pi * j / n), y, r * math.cos(2 * math.pi * j / n))) for r, y in pr for j in range(n)]; F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(pr) - 1) for j in range(n)]
        me = bpy.data.meshes.new(p["name"]); me.from_pydata(V, [], F); o = put(bpy.data.objects.new(p["name"], me)); bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.remove_doubles(threshold=1e-6); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT")
        o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(50))
        if p.get("uv"):                                                                    # round the part left to right, along its profile up and down: brushed metal streaks run round it
            q = np.r_[0, np.cumsum(np.hypot(*np.diff(pr, axis=0).T))]; u = o.data.uv_layers.new(); from mathutils.kdtree import KDTree
            kd = KDTree(len(pr))
            for i_, (r_, y_) in enumerate(pr): kd.insert((r_, y_, 0), i_)
            kd.balance()
            for f in o.data.polygons:
                ctr = math.atan2(f.center.x, -f.center.y)
                for li in f.loop_indices:
                    c_ = o.data.vertices[o.data.loops[li].vertex_index].co; r_ = math.hypot(c_.x, c_.y); a_ = ctr if r_ < 1e-6 else math.atan2(c_.x, -c_.y); a_ += 2 * math.pi * round((ctr - a_) / (2 * math.pi)); u.data[li].uv = (a_ / (2 * math.pi), float(q[kd.find((r_ * 100, c_.z * 100, 0))[1]]) / 6)
    elif p["kind"] == "surface":                                                           # a closed grid given point by point
        Z = np.load(out / p["file"]); V, w = Z["V"], int(Z["w"]); h = len(V) // w; F = [(i * w + j, i * w + (j + 1) % w, (i + 1) * w + (j + 1) % w, (i + 1) * w + j) for i in range(h - 1) for j in range(w)]
        me = bpy.data.meshes.new(p["name"]); me.from_pydata([B(v) for v in V], [], F); o = put(bpy.data.objects.new(p["name"], me)); bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.remove_doubles(threshold=1e-6); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT"); o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
        if "UV" in Z.files:                                                               # points were merged, so the place on the skin is found again by position
            from mathutils.kdtree import KDTree
            kd = KDTree(len(V))
            for i_, v_ in enumerate(V): kd.insert(B(v_), i_)
            kd.balance(); u = o.data.uv_layers.new()
            for l in o.data.loops: u.data[l.index].uv = Z["UV"][kd.find(o.data.vertices[l.vertex_index].co)[1]]
    elif p["kind"] == "plate":                                                             # a flat outline with holes, given a thickness and rounded edges, lying level with its top at y
        c = bpy.data.curves.new(p["name"], "CURVE"); c.dimensions = "2D"; c.fill_mode = "BOTH"; be = p.get("bevel", .04) / 100; c.extrude = p["thick"] / 200 - be; c.bevel_depth = be; c.bevel_resolution = 4; c.offset = -be
        for ring in [p["outline"]] + p.get("holes", []):
            s = c.splines.new("POLY"); s.points.add(len(ring) - 1); s.use_cyclic_u = True
            for q, (x, z) in zip(s.points, ring): q.co = (x / 100, -z / 100, 0, 1)
        o = put(bpy.data.objects.new(p["name"], c)); o.location.z = (p["y"] - p["thick"] / 2) / 100; bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.convert(target="MESH"); o = bpy.context.object; o.name = p["name"]
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.remove_doubles(threshold=1e-6); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode="OBJECT"); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40)); w_ = o.modifiers.new("w", "WEIGHTED_NORMAL"); w_.keep_sharp = True; w_.weight = 100; bpy.ops.object.modifier_apply(modifier="w")          # flat stays flat right up to the rounded edge
        while o.data.uv_layers: o.data.uv_layers.remove(o.data.uv_layers[0])
        u = o.data.uv_layers.new(); x0, z0, x1, z1 = p["uv_box"] if "uv_box" in p else (0, 0, 1, 1)
        for l in o.data.loops: v = o.data.vertices[l.vertex_index].co; u.data[l.index].uv = ((v.x * 100 - x0) / (x1 - x0), 1 - (-v.y * 100 - z0) / (z1 - z0))
        top = p.get("top_material")
        if top:
            o.data.materials.append(mat(p["material"])); o.data.materials.append(mat(top))
            for f in o.data.polygons: f.material_index = 1 if f.normal.z > .9 else 0
    elif p["kind"] == "wrap":                                                              # print as real shapes: filled outlines and words, cut into narrow strips and bent round the bottle (or laid flat on a lid), then given a hair of thickness
        bits = []
        for it in p["items"]:
            if "text" in it:
                c = bpy.data.curves.new("t", "FONT"); c.body = it["text"]; c.size = it["size"] * 1.38 / 100; c.align_x = it.get("align", "LEFT"); fp = Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if it.get("bold") else "Arial.ttf"); c.font = bpy.data.fonts.load(str(fp)) if fp.exists() else c.font; c.resolution_u = 6; t = put(bpy.data.objects.new("t", c)); t.location = (it["at"][0] / 100, it["at"][1] / 100, 0)
            else:
                c = bpy.data.curves.new("t", "CURVE"); c.dimensions = "2D"; c.fill_mode = "BOTH"
                for ring in it["rings"]:
                    s = c.splines.new("POLY"); s.points.add(len(ring) - 1); s.use_cyclic_u = True
                    for q, (x, y) in zip(s.points, ring): q.co = (x / 100, y / 100, 0, 1)
                t = put(bpy.data.objects.new("t", c))
            bits.append(t)
        bm = bmesh.new()
        for t in bits:
            bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(t); me.transform(Matrix.Translation(t.location)); bm.from_mesh(me); bpy.data.objects.remove(t)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7); R_ = p.get("radius")
        if R_:
            xs = [v.co.x for v in bm.verts]; st_ = R_ / 100 * math.radians(1.5); x = math.floor(min(xs) / st_) * st_
            while x < max(xs): bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=(x, 0, 0), plane_no=(1, 0, 0), dist=1e-8); x += st_
        for f in bm.faces:
            if f.normal.z < 0: f.normal_flip()
        r_ = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces)); top_ = [v for v in r_["geom"] if isinstance(v, bmesh.types.BMVert)]
        for v in top_: v.co.z += p["thick"] / 100
        for v in bm.verts:
            x, y, h = v.co
            if R_: an = x / (R_ / 100); q = R_ / 100 + .00003 + h; v.co = (q * math.sin(an), -q * math.cos(an), y)
            else: v.co = (x, y, p["flat"] / 100 + .00002 + h)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces); left = set(bm.faces)
        while left:                                                                        # every letter on its own: one turned inside out is turned back
            s = [left.pop()]; isl = []
            while s:
                f = s.pop(); isl.append(f)
                for e in f.edges:
                    for g_ in e.link_faces:
                        if g_ in left: left.remove(g_); s.append(g_)
            if sum(f.calc_center_median().dot(f.normal) * f.calc_area() for f in isl) / 3 < 0: [f.normal_flip() for f in isl]
        me = bpy.data.meshes.new(p["name"]); bm.to_mesh(me); bm.free(); o = put(bpy.data.objects.new(p["name"], me))
    elif p["kind"] == "glb":
        before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=p["file"]); new = [o for o in bpy.data.objects if o not in before]; o = [x for x in new if x.type == "MESH"][0]; o.parent = None; o.matrix_world = Matrix(); o.name = p["name"]
        if p.get("open_top"):
            bm = bmesh.new(); bm.from_mesh(o.data); bm.normal_update(); top = max(v.co.z for v in bm.verts); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.z > .9 and f.calc_center_median().z > top - .002], context="FACES"); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-6); bmesh.ops.dissolve_degenerate(bm, dist=2e-6, edges=bm.edges)
            o.data.materials.append(mat(p["inside"])); w = p["wall"] / 100; hx, hy, lo_ = max(v.co.x for v in bm.verts), max(v.co.y for v in bm.verts), min(v.co.z for v in bm.verts); rim = [e for e in bm.edges if e.is_boundary]; faces = list(bm.faces); twin_ = {}
            for v in list(bm.verts): twin_[v] = bm.verts.new((v.co.x * (1 - w / hx), v.co.y * (1 - w / hy), max(v.co.z, lo_ + w) if v.co.z < top - 1e-5 else v.co.z))                    # the inside is the outside moved in by the board's thickness, joined at the rim: always closed
            for f in faces:
                try: q = bm.faces.new([twin_[v] for v in reversed(f.verts)]); q.material_index = 1; q.smooth = True
                except ValueError: pass
            for e in rim:
                a_, b_ = e.verts; q = bm.faces.new([a_, b_, twin_[b_], twin_[a_]]); q.material_index = 1
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); bpy.ops.object.select_all(action="DESELECT"); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.mesh.customdata_custom_splitnormals_clear(); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))          # its old lighting belonged to the closed box
        if p.get("at"):
            for i, (x, y, z, rx, ry, rz) in enumerate(p["at"]):
                q = o if i == 0 else put(bpy.data.objects.new(f"{p['name']}{i}", o.data)); q.matrix_world = Matrix.Translation(B((x, y, z))) @ Matrix.Rotation(math.radians(ry), 4, "Z") @ Matrix.Rotation(math.radians(rx), 4, "X") @ Matrix.Rotation(math.radians(rz), 4, "Y")
        continue
    if p.get("at"): o.location += B(p["at"])
    if not o.data.materials: o.data.materials.append(mat(p["material"]))
    bpy.ops.object.select_all(action="DESELECT")
for o in J.get("turn", []): pass
bpy.ops.export_scene.gltf(filepath=str(out / "model.glb"), export_format="GLB", export_yup=True, export_image_format="JPEG" if any(p["kind"] == "glb" for p in J["parts"]) else "AUTO", export_image_quality=93)
facts = dict(open_edges={}, poke_cm=None)
for o in [o for o in bpy.data.objects if o.type == "MESH" and not (o.name.startswith("stick") and o.name != "stick")]:
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-7); bmesh.ops.dissolve_degenerate(bm, dist=2e-7, edges=bm.edges); facts["open_edges"][o.name] = sum(e.is_boundary for e in bm.edges); bm.free()
bx = bpy.data.objects.get("box")
if bx: bpy.ops.object.select_all(action="DESELECT"); bx.select_set(True); bpy.ops.export_scene.gltf(filepath=str(out / "box_only.glb"), export_format="GLB", use_selection=True, export_image_format="NONE")
if bx:                                                                                    # how far any stick reaches past the inside of the box's walls, below its rim
    V = np.array([bx.matrix_world @ v.co for v in bx.data.vertices]); hx, hy, top = V[:, 0].max() - .0006, V[:, 1].max() - .0006, V[:, 2].max(); worst = -1.0
    for o in [o for o in bpy.data.objects if o.name.startswith("stick")]:
        S = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", S); S = S.reshape(-1, 3) @ np.array(o.matrix_world.to_3x3()).T + np.array(o.matrix_world.translation); S = S[S[:, 2] < top]; worst = max(worst, float((np.abs(S[:, 0]) - hx).max()), float((np.abs(S[:, 1]) - hy).max()))
    facts["poke_cm"] = round(worst * 100, 3)
P_ = np.array([o.matrix_world @ Vector(c) for o in bpy.data.objects if o.type == "MESH" for c in o.bound_box]); facts["size_cm"] = [round(float(v) * 100, 2) for v in np.ptp(P_, 0)[[0, 2, 1]]]; (out / "facts.json").write_text(json.dumps(facts))
def volume(f):
    """The exporter leaves out how thick see-through parts are; without it they show no colour of their own in a viewer."""
    import struct
    b = f.read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); rest = b[20 + n:]; hit = False
    for m in j.get("materials", []):
        s = J["materials"].get(m["name"], {})
        if s.get("tint"): m.setdefault("extensions", {})["KHR_materials_volume"] = dict(thicknessFactor=s["thick_cm"] / 100, attenuationDistance=s["tint_cm"] / 100, attenuationColor=s["tint"]); m["extensions"].setdefault("KHR_materials_transmission", {})["transmissionFactor"] = s.get("through", 1); m["extensions"].setdefault("KHR_materials_ior", {})["ior"] = s.get("ior", 1.45); hit = True
        if s.get("aniso"): m.setdefault("extensions", {})["KHR_materials_anisotropy"] = dict(anisotropyStrength=s["aniso"], anisotropyRotation=math.pi / 2); hit = True
        if s.get("sheen"): m["extensions"]["KHR_materials_sheen"] = dict(sheenColorFactor=s["sheen"], sheenRoughnessFactor=s["sheen_rough"])
    if hit: j["extensionsUsed"] = sorted(set(j.get("extensionsUsed", [])) | {e for m in j["materials"] for e in m.get("extensions", {})} | ({"KHR_materials_sheen"} if any("KHR_materials_sheen" in m.get("extensions", {}) for m in j["materials"]) else set())); s = json.dumps(j).encode(); s += b" " * (-len(s) % 4); f.write_bytes(struct.pack("<III", 0x46546C67, 2, 20 + len(s) + len(rest)) + struct.pack("<II", len(s), 0x4E4F534A) + s + rest)
volume(out / "model.glb")
if "noviews" in a: sys.exit()
P = [o.matrix_world @ Vector(c) for o in bpy.data.objects if o.type == "MESH" for c in o.bound_box]; lo, hi = np.min(P, 0), np.max(P, 0); tgt = Vector((lo + hi) / 2); R = float(np.linalg.norm(hi - lo))
s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = smp; s.cycles.use_denoising = True; s.cycles.transmission_bounces = 16; s.render.resolution_x = s.render.resolution_y = 1200; s.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.82, .82, .82, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .6; k = (R / .35) ** 2
for loc, e, sz in (((-.5, -.8, .9), 4.5, .5), ((.7, -.6, .5), 2, .5), ((.1, .8, .7), 3, .5)):
    l = bpy.data.lights.new("l", "AREA"); l.energy, l.size = e * k, sz * R / .35; o = bpy.data.objects.new("l", l); o.location = tgt + Vector(loc) * R / .35; put(o); o.rotation_euler = (tgt - o.location).to_track_quat("-Z", "Y").to_euler()
cam = put(bpy.data.objects.new("c", bpy.data.cameras.new("c"))); s.camera = cam; cam.data.lens = 85; (out / "checks").mkdir(exist_ok=True); cam.data.clip_start = .001
for n, (az, el) in dict(front=(0, 8), quarter=(40, 30), side=(90, 5), back=(180, 8), top=(0, 89), under=(20, -45)).items():
    x, e = math.radians(az), math.radians(el); cam.location = tgt + Vector((math.sin(x) * math.cos(e), -math.cos(x) * math.cos(e), math.sin(e))) * R * 2.5; cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler(); s.render.filepath = str(out / "checks" / f"{n}.png"); bpy.ops.render.render(write_still=True)
