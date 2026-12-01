"""Every fault that can be read from a model itself, processor only.
Holes:  open edges, faces turned inside out, tunnels straight through a part, the inside seen first from outside (60,000 sight lines), see-through pixels, and air leaking in through a narrow gap between parts.
Others: wrong lighting, needle kinks, flicker (between parts and within one), crumbs, parts that float, a colour step at a texture join, smeared or mirrored print, print doubled by thick clear plastic.
tests/broken.py makes one broken model per fault; tests/test_broken.py shows each is found and the good ones stay quiet. What a product really has (a hanging hole, a ring) is declared in its
recipe under "hunt": {"sheets": [parts that are cloth, not solids], "tunnels": {part: how many, or -1 for lettering}, "alpha": [parts], "pocket": true when air really reaches inside by narrow ways}.
Then, with "pictures", every part is photographed ALONE, from all round, above, below and down inside. Usage: blender -b -P blender_faults.py -- MODEL.glb OUT_DIR [ALLOW.json] [pictures]"""
import bpy, bmesh, sys, math, json, struct
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
a = sys.argv[sys.argv.index("--") + 1:]; out = Path(a[1]); out.mkdir(parents=True, exist_ok=True); allow = next((json.loads(Path(x).read_text()) for x in a[2:] if x.endswith(".json")), {}); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=a[0]); bpy.context.view_layer.update()
raw = open(a[0], "rb").read(); J = json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]]); gl = {m.get("name"): m for m in J.get("materials", [])}
seen, parts = set(), []
for o in [o for o in bpy.data.objects if o.type == "MESH"]:
    if o.data.name not in seen: seen.add(o.data.name); parts.append(o)                       # thirty sticks are one stick
everything = [o for o in bpy.data.objects if o.type == "MESH"]; sheets = set(allow.get("sheets", [])); tunnels = allow.get("tunnels", {}); base = lambda o: o.name.split(".")[0]; pics = {}
def picture(m):
    """A material's colour picture as an array (h, w, 4), rows from the bottom."""
    if m is None or not m.use_nodes: return None
    if m.name in pics: return pics[m.name]
    r = None
    for n in m.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image and any(l.to_socket.name == "Base Color" for l in n.outputs["Color"].links): i = n.image; p = np.empty(i.size[0] * i.size[1] * 4, np.float32); i.pixels.foreach_get(p); r = p.reshape(i.size[1], i.size[0], 4)
    pics[m.name] = r; return r
F, trees, pos = {}, {}, {}
for o in parts:
    me = o.data; n = len(me.polygons); g = lambda k, s=3: (lambda v: (me.polygons.foreach_get(k, v), v.reshape(-1, s) if s > 1 else v)[1])(np.empty(n * s)); area, nor, ctr = g("area", 1), g("normal"), g("center"); ln = np.empty(len(me.loops) * 3); me.corner_normals.foreach_get("vector", ln); ln = ln.reshape(-1, 3)
    tot = np.empty(n, int); me.polygons.foreach_get("loop_total", tot); fi = np.repeat(np.arange(n), tot); low = np.full(n, 2.0); np.minimum.at(low, fi, (ln * nor[fi]).sum(1)); vi = np.empty(len(me.loops), int); me.loops.foreach_get("vertex_index", vi); co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); st = np.r_[0, np.cumsum(tot)[:-1]]; T = vi[st[:, None] + np.arange(3)]; edge = np.zeros(n)
    for k in range(3): edge = np.maximum(edge, np.linalg.norm(co[T[:, k]] - co[T[:, (k + 1) % 3]], axis=1))
    size = float(np.ptp(co, 0).max()); high = 2 * area / np.maximum(edge, 1e-12); dark = (low < .5) & (edge > max(size * .004, 3e-4)) & (high > 3e-5); W = lambda i: [round(float(v) * 100, 2) for v in o.matrix_world @ Vector(ctr[int(i)])]; f = F[base(o)] = dict(size_cm=round(size * 100, 2), faces=n, shading=int(dark.sum()), shading_at=[W(i) for i in np.where(dark)[0][:8]])
    un = (low < math.cos(math.radians(11))) & (edge > size * .03) & (area > area.sum() * .002); f["uneven_pct"] = round(float(area[un].sum() / max(area.sum(), 1e-20) * 100), 2); f["uneven_at"] = [W(i) for i in np.where(un)[0][:4]]              # a big flat face whose shade changes across it: streaks on a printed scoop's handle
    key = np.round(co / 2e-7).astype(np.int64); _, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel(); Q = wid[T]; ok = (Q[:, 0] != Q[:, 1]) & (Q[:, 1] != Q[:, 2]) & (Q[:, 0] != Q[:, 2]); Fo = np.where(ok)[0]; Q = Q[ok]                      # the skin itself, its texture joins welded
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 0]]]); ef = np.tile(Fo, 3); key2 = np.minimum(E[:, 0], E[:, 1]) * (wid.max() + 1) + np.maximum(E[:, 0], E[:, 1]); fwd = E[:, 0] < E[:, 1]; uq, inv, cnt = np.unique(key2, return_inverse=True, return_counts=True); inv = inv.ravel(); nf = np.bincount(inv, weights=fwd); once = cnt == 1; same = (cnt == 2) & (nf != 1)
    par = np.arange(wid.max() + 1)                                                          # the separate pieces
    def root(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    lab = np.arange(wid.max() + 1)
    while True:                                                                             # spread the smallest number along every edge
        m = lab.copy(); np.minimum.at(m, E[:, 0], lab[E[:, 1]]); np.minimum.at(m, E[:, 1], lab[E[:, 0]]); m = m[m]
        if (m == lab).all(): break
        lab = m
    used = np.unique(Q); pieces, pid = np.unique(lab[used], return_inverse=True); ext = []
    W0 = np.zeros((wid.max() + 1, 3)); W0[wid] = co
    for k in range(len(pieces)): ext.append(float(np.ptp(W0[used[pid.ravel() == k]], 0).max())) if len(pieces) < 400 else ext.append(1.0)
    V_, E_, F_ = len(used), len(uq), len(Q); genus = int(round(len(pieces) - (V_ - E_ + F_) / 2)) if not once.any() else 0; vol = float(np.einsum("ij,ij->i", W0[Q[:, 0]], np.cross(W0[Q[:, 1]], W0[Q[:, 2]])).sum() / 6); sheet = base(o) in sheets; f["flat_cm"] = round(float(np.ptp(co, 0).min()) * 100, 3)
    pv = np.bincount(np.searchsorted(pieces, lab[Q[:, 0]]), weights=np.einsum("ij,ij->i", W0[Q[:, 0]], np.cross(W0[Q[:, 1]], W0[Q[:, 2]])) / 6, minlength=len(pieces)); turned = int((pv < -1e-13).sum()) if not sheet and not once.any() else 0      # each piece on its own: one letter can be inside out among fifty
    f.update(pieces=len(pieces), crumbs=sum(k < 4e-4 for k in ext) if len(ext) > 1 else 0, open_edges=0 if sheet else int(once.sum()), open_at=[] if sheet else [[round(float(v) * 100, 2) for v in o.matrix_world @ Vector(W0[E[np.where(inv == k)[0][0], 0]])] for k in np.where(once)[0][:5]], flipped=0 if sheet else int(same.sum()), inside_out=turned, tunnels=0 if sheet or tunnels.get(base(o)) == -1 else max(0, genus - tunnels.get(base(o), 0)), missing_tunnels=max(0, tunnels.get(base(o), 0) - genus) if tunnels.get(base(o), 0) > 0 else 0)
    two = np.where(cnt == 2)[0]; order = np.argsort(inv, kind="stable"); first = np.r_[0, np.cumsum(cnt)[:-1]]; A, Bf = ef[order[first[two]]], ef[order[first[two] + 1]]; u = (nor[A] * nor[Bf]).sum(1); best = np.full(n, -1.0); np.maximum.at(best, A, u); np.maximum.at(best, Bf, u); kink = (best < .64) & (edge > max(size * .01, 5e-4)) & (edge > 40 * high) & (high > 2e-6); knife = two[u < -.85]; kl = np.linalg.norm(W0[E[order[first[knife]], 0]] - W0[E[order[first[knife]], 1]], axis=1) if len(knife) else np.zeros(0); kf = ef[order[first[knife]]][kl > max(size * .01, 5e-4)] if len(knife) else np.zeros(0, int); f["needles"] = int(kink.sum()) + (0 if sheet else len(kf)); f["needles_at"] = [W(i) for i in [*np.where(kink)[0][:4], *kf[:4]]]                      # a long thin fin, or a surface folded back on itself
    # texture: a step at a join, smeared, mirrored, see-through
    f.update(seam_cm=0.0, seam_at=[], smear_cm2=0.0, smear_at=[], mirror_cm2=0.0, clear_cm2=0.0); uvl = me.uv_layers.active
    if uvl:
        uv = np.empty(len(me.loops) * 2); uvl.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)[st[:, None] + np.arange(3)]; mi = np.empty(n, int); me.polygons.foreach_get("material_index", mi)
        for k, m in enumerate(me.materials):
            px = picture(m); on = np.where((mi == k) & (area > 1e-11))[0]
            if px is None or not len(on): continue
            H, Wd = px.shape[:2]; at = lambda q: px[np.clip((np.mod(q[:, 1], 1) if q[:, 1].min() < -.01 or q[:, 1].max() > 1.01 else np.clip(q[:, 1], 0, .99999)) * H, 0, H - 1).astype(int), np.clip(np.mod(q[:, 0], 1) * Wd, 0, Wd - 1).astype(int)]; P3 = co[T[on]]; e1, e2 = P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]; x = e1 / (np.linalg.norm(e1, axis=1)[:, None] + 1e-20); y = np.cross(nor[on], x); M = np.zeros((len(on), 2, 2)); M[:, 0, 0] = (e1 * x).sum(1); M[:, 0, 1] = (e2 * x).sum(1); M[:, 1, 0] = (e1 * y).sum(1); M[:, 1, 1] = (e2 * y).sum(1); U2 = np.stack([uv[on, 1] - uv[on, 0], uv[on, 2] - uv[on, 0]], 2) * np.array([Wd, H])[None, :, None]
            det = np.linalg.det(M); good = np.abs(det) > 1e-14; Jm = np.zeros_like(M); Jm[good] = U2[good] @ np.linalg.inv(M[good]); dj = np.linalg.det(Jm); s = np.linalg.svd(Jm, compute_uv=False) / 100; c = uv[on].mean(1); r = max(2, int(Wd * .003)); off = np.array([[0, 0], [r, 0], [-r, 0], [0, r], [0, -r]]) / [Wd, H]; smp = np.stack([at(c + d)[:, :3] for d in off], 1); busy = smp.std(1).max(1) > .05
            sm = good & busy & (s[:, 1] < 12) & (s[:, 0] > 4 * s[:, 1]); f["smear_cm2"] = round(float(area[on][sm].sum() * 1e4), 2); f["smear_at"] = [W(i) for i in on[sm][:4]]; mr = good & busy & (dj < 0) & (not sheet); f["mirror_cm2"] = round(float(area[on][mr].sum() * 1e4), 2)
            if base(o) not in allow.get("alpha", []) and px[..., 3].min() < .98 and gl.get(m.name, {}).get("alphaMode", "OPAQUE") != "OPAQUE": cl = at(c)[:, 3] < .9; f["clear_cm2"] = round(float(area[on][cl].sum() * 1e4), 2)
            both = np.where((mi[A] == k) & (mi[Bf] == k) & (u > .82))[0]
            if len(both):
                ea = order[first[two[both]]]; eb = order[first[two[both]] + 1]; fa, fb = ef[ea], ef[eb]; row = {}
                def mids(e, fx):
                    """Half-way along the edge, a hair inside its own face, in texture."""
                    q0, q1 = E[e, 0], E[e, 1]; w = wid[T[fx]]; i0, i1 = (w == q0[:, None]).argmax(1), (w == q1[:, None]).argmax(1); rr = np.arange(len(fx)); mm = (uv[fx, i0] + uv[fx, i1]) / 2; return mm, mm + (uv[fx].mean(1) - mm) * .12
                ma, ia = mids(ea, fa); mb, ib = mids(eb, fb); cut = np.abs(ma - mb).max(1) > 1.5 / max(Wd, H)
                if cut.any():
                    col = lambda q: np.median(np.stack([at(q + d)[:, :3] for d in off * .5]), 0); ca, cb = col(ia[cut]), col(ib[cut]); L = np.linalg.norm(W0[E[ea[cut], 0]] - W0[E[ea[cut], 1]], axis=1); step = np.abs(ca - cb).max(1) > .07; f["seam_cm"] = round(float(L[step].sum() * 100), 2); f["seam_at"] = [W(i) for i in fa[cut][step][:4]]
    trees[o.name] = (o, BVHTree.FromPolygons([o.matrix_world @ v.co for v in me.vertices], [p.vertices[:] for p in me.polygons]), T)
rng = np.random.default_rng(5); TH = 1.2e-5                                                  # two sheets nearer than 0.0012 cm fight over the same pixels
for n_, (o, t, T) in trees.items():
    P = o.data.polygons; pick = rng.choice(len(P), min(20000, len(P)), replace=False); M, R3 = o.matrix_world, o.matrix_world.to_3x3(); hit = {}; own = 0; own_at = []; co = o.data.vertices
    for i in pick:
        i = int(i)
        if P[i].area < 1e-10: continue
        c = M @ P[i].center; nn = (R3 @ P[i].normal).normalized()
        for m_, (_, tt, _) in trees.items():
            if m_ == n_: continue
            r = tt.find_nearest(c, TH)
            if r[0] is not None and abs(nn.dot(r[1])) > .98: hit[m_] = hit.get(m_, 0) + 1
        for d in (1, -1):
            r = t.ray_cast(c + nn * d * 4e-7, nn * d, TH)
            if r[0] is not None and r[2] != i and abs(nn.dot(r[1])) > .98 and not set(T[r[2]]) & set(T[i]): own += 1; own_at.append([round(float(v) * 100, 2) for v in c]); break
    F[base(o)]["flicker"] = {k: v for k, v in hit.items() if v >= 3}
    if own >= 3: F[base(o)]["flicker"]["itself"] = own; F[base(o)]["itself_at"] = own_at[:12]
if len(everything) > 1:                                                                      # a part that touches nothing
    al = {o.name: BVHTree.FromPolygons([o.matrix_world @ v.co for v in o.data.vertices], [p.vertices[:] for p in o.data.polygons]) for o in everything if len(everything) < 40 or o.name in trees}
    for o in parts:
        vs = o.data.vertices; st_ = max(1, len(vs) // 400); d = 9.0
        for v in list(vs)[::st_]:
            c = o.matrix_world @ v.co
            for m_, tt in al.items():
                if m_ != o.name:
                    r = tt.find_nearest(c)
                    if r[0] is not None: d = min(d, r[3])
        F[base(o)]["floats_cm"] = round(d * 100, 2)
# what is seen first from outside: the inside of anything solid means a hole
P = np.array([o.matrix_world @ Vector(c) for o in everything for c in o.bound_box]); lo, hi = P.min(0), P.max(0); mid = (lo + hi) / 2; R = float(np.linalg.norm(hi - lo)) / 2; dg = bpy.context.evaluated_depsgraph_get(); ins = {}
for k in range(60000):
    v = rng.normal(size=3); v /= np.linalg.norm(v); tgt = lo + (hi - lo) * rng.random(3); org = tgt + v * R * 3; d = -v; hitok, loc, nrm, idx, ob, mx = bpy.context.scene.ray_cast(dg, Vector(org), Vector(d))
    if not hitok or base(ob) in sheets: continue
    g_ = (mx.to_3x3() @ ob.data.polygons[idx].normal).normalized() if idx < len(ob.data.polygons) else nrm
    if g_.dot(Vector(d)) > .02: e_ = ins.setdefault(base(ob), [0, []]); e_[0] += 1; e_[1].append([round(float(x) * 100, 2) for x in loc]) if len(e_[1]) < 5 else None
for n_, (k, at_) in ins.items():
    if n_ in F: F[n_]["inside_seen"] = k; F[n_]["inside_at"] = at_
# clear plastic that shifts the print lying on it
for m in J.get("materials", []):
    x = m.get("extensions", {}); th = x.get("KHR_materials_volume", {}).get("thicknessFactor", 0)
    if x.get("KHR_materials_transmission", {}).get("transmissionFactor", 0) > .3 and th > 6e-4:
        for o in parts:
            if any(q and q.name == m["name"] for q in o.data.materials):
                for q in parts:
                    if q is o: continue
                    vs = q.data.vertices; near = sum(1 for v in list(vs)[::max(1, len(vs) // 200)] if (trees[o.name][1].find_nearest(q.matrix_world @ v.co, 3e-4)[0] is not None))
                    if near > 40: F[base(o)].setdefault("ghost", []).append(q.name)
# small boxes of space, for the leak test in hunt.py
vox = 2 * R / 150; off_ = lo - 4 * vox; dim = np.ceil((hi - lo) / vox).astype(int) + 9; G = np.zeros(dim, np.uint8)
for o in everything:
    me = o.data; co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); M = np.array(o.matrix_world); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]; tri = np.array([p.vertices[:3] for p in me.polygons]); A3 = co[tri]; L = np.maximum(np.linalg.norm(A3[:, 1] - A3[:, 0], axis=1), np.linalg.norm(A3[:, 2] - A3[:, 0], axis=1)); k = np.clip(np.ceil(L / (vox * .5)).astype(int), 1, 400)
    for kk in np.unique(k):
        S = A3[k == kk]; i, j = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1)); w = i + j <= kk; a_, b_ = i[w] / kk, j[w] / kk
        for c0 in range(0, len(S), max(1, 400000 // len(a_))):
            s_ = S[c0:c0 + max(1, 400000 // len(a_))]; pt = s_[:, None, 0] + (s_[:, 1] - s_[:, 0])[:, None] * a_[None, :, None] + (s_[:, 2] - s_[:, 0])[:, None] * b_[None, :, None]; q = ((pt.reshape(-1, 3) - off_) / vox).astype(int); G[q[:, 0], q[:, 1], q[:, 2]] = 1
np.savez_compressed(out / "space.npz", G=G, vox=vox, off=off_); (out / "faults.json").write_text(json.dumps(F, indent=1, default=lambda v: v.item()))
if "pictures" not in a: sys.exit()
sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 6; sc.cycles.use_denoising = True; sc.render.resolution_x = sc.render.resolution_y = 620; sc.view_settings.view_transform = "Standard"; w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.75, .75, .75, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .6
L = bpy.data.objects.new("l", bpy.data.lights.new("l", "SUN")); L.data.energy = 2.2; bpy.context.collection.objects.link(L); cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); bpy.context.collection.objects.link(cam); sc.camera = cam; cam.data.lens = 60; cam.data.clip_start = .0005
for o in parts:
    for q in bpy.data.objects:
        if q.type == "MESH": q.hide_render = q is not o
    P = np.array([o.matrix_world @ Vector(c) for c in o.bound_box]); lo, hi = P.min(0), P.max(0); mid = Vector((lo + hi) / 2); R = float(np.linalg.norm(hi - lo)); top = Vector((mid.x, mid.y, hi[2])); V = [(f"{az:03d}_{el:+d}", az, el, mid, R * 1.75) for el, azs in ((20, range(0, 360, 60)), (-30, (0, 90, 180, 270)), (70, (30, 210)), (88, (0,)), (-88, (0,))) for az in azs]
    V += [(f"in_{az:03d}", az, 62, Vector((mid.x, mid.y, lo[2] + .62 * (hi[2] - lo[2]))), R * .95) for az in (0, 90, 180, 270)] + [("in_down", 0, 89, Vector((mid.x, mid.y, lo[2])), R * 1.05)]
    for nm, az, el, tg, dist in V:
        A, E = math.radians(az), math.radians(el); d = Vector((math.sin(A) * math.cos(E), -math.cos(A) * math.cos(E), math.sin(E))); cam.location = tg + d * dist; cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler(); L.rotation_euler = (-(d + Vector((.5, .2, .6)))).to_track_quat("-Z", "Y").to_euler(); sc.render.filepath = str(out / f"{o.name}__{nm}.png"); bpy.ops.render.render(write_still=True)
