"""The artifact hunt. Runs on every finished model before it is shown.
Holes and showing lining are counted in the pictures from blender_hunt.py; jagged outlines are measured on the edge itself. Usage: hunt.py MODEL.glb OUT_DIR [LINING,PARTS] [ONE,SIDED,PARTS] [RECIPE.json, for what the product really has]"""
import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).parent

def jagged(curve, limit=.008):
    """Where an edge that should be smooth has visible flats: how far (cm) each corner sticks out from the smooth line. Returns the worst one, 0 if fine."""
    c = np.asarray(curve, float); d = np.diff(c, axis=0); L = np.linalg.norm(d, axis=1); d, L = d[L > 1e-5], L[L > 1e-5]; u = d / L[:, None]; t = np.arccos(np.clip((u[:-1] * u[1:]).sum(1), -1, 1)); s = np.minimum(L[:-1], L[1:]) * t / 8
    worst = float(s.max()) if len(s) else 0.0; return worst if worst > limit else 0.0

def spots(im, mm2, below=False):
    """Holes (background seen inside the outline), lining (red; fine from below) and backs (blue) in one hunt picture. Spots under 4 pixels are edge noise."""
    b, g, r = (im[..., i].astype(int) for i in range(3)); bg = (b > 128) & (r > 128) & (g < 128); red = (r > 128) & (b < 128) & (g < 128); out = []
    n, lab, st, ce = cv2.connectedComponentsWithStats(bg.astype(np.uint8), connectivity=4); edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    out += [("hole", tuple(map(int, ce[k])), round(float(st[k, 4] * mm2), 2)) for k in range(1, n) if k not in edge and st[k, 4] >= 2]
    for what, mask in (("lining showing", red & (not below)), ("gap: the back of a part", (b > 128) & (r < 128) & (g < 128))):
        n, lab, st, ce = cv2.connectedComponentsWithStats(mask.astype(np.uint8)); out += [(what, tuple(map(int, ce[k])), round(float(st[k, 4] * mm2), 2)) for k in range(1, n) if st[k, 4] >= 4]
    return out

SAY = dict(open_edges="HOLE: {} open edges", flipped="HOLE: {} edges where faces turn inside out", inside_out="HOLE: {} pieces are inside out", tunnels="HOLE: {} holes right through it that the product doesn't have", missing_tunnels="{} real holes are missing", inside_seen="HOLE: its inside is seen from outside on {} sight lines",
           clear_cm2="HOLE: {} cm2 of it is see-through", shading="{} faces lit the wrong way (dark slits)", uneven_pct="streaky shading on {}% of it: flat faces that aren't shaded flat", needles="{} needle kinks", crumbs="{} floating crumbs", seam_cm="a colour step along {} cm of texture join", smear_cm2="{} cm2 of smeared print", mirror_cm2="{} cm2 of mirrored print")
LIMIT = dict(uneven_pct=1.0, inside_seen=2, seam_cm=.8, smear_cm2=.25, mirror_cm2=.25, clear_cm2=.005, needles=2)

def layers(M):
    """Connected air in a block of space: cv2 finds it in each layer, then layers are joined. Returns a label for every box (0 = not air)."""
    Z = np.zeros(M.shape, np.int32); k = 0
    for z in range(M.shape[0]): n, l = cv2.connectedComponents(M[z].astype(np.uint8), connectivity=4); Z[z] = np.where(l > 0, l + k, 0); k += n
    p = np.arange(k + 1)
    def f(x):
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    for z in range(1, M.shape[0]):
        m = (Z[z] > 0) & (Z[z - 1] > 0)
        for a, b in np.unique(np.stack([Z[z][m], Z[z - 1][m]], 1), axis=0): p[f(a)] = f(b)
    return np.array([f(x) for x in range(k + 1)])[Z]

def grow(M, r):
    k = np.ones((2 * r + 1,) * 2, np.uint8); A = np.stack([cv2.dilate(s, k) for s in M.astype(np.uint8)]); return np.max([np.roll(A, d, 0) for d in range(-r, r + 1)], 0) > 0

def leaks(npz):
    """Air that gets inside only by squeezing through a narrow gap: cm3 of inside that a plug would have kept dry. A wide opening (a box's top) is not a gap."""
    z = np.load(npz); G = np.pad(z["G"] > 0, 9); air = layers(~G); out0 = air == air[0, 0, 0]; r = int(np.clip(np.ceil(.16 / (float(z["vox"]) * 100)), 1, 4)); S = grow(G, r); a1 = layers(~S); out1 = grow(a1 == a1[0, 0, 0], r + 2); wet = out0 & ~out1; l = layers(wet); n = np.bincount(l.ravel()); n[0] = 0; v = float(z["vox"]) * 100; return round(float(n.max() * v ** 3), 2) if n.max() > 150 else 0.0

def faults(glb, out, allow=None):
    """Everything blender_faults.py reads from the model, in words. `allow` is the recipe's "hunt": what the real product has."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); allow = allow or {}; (out / "allow.json").write_text(json.dumps(allow)); q = subprocess.run(["blender", "-b", "-P", str(HERE / "blender_faults.py"), "--", str(glb), str(out), str(out / "allow.json")], capture_output=True, timeout=1800); F = json.loads((out / "faults.json").read_text()) if q.returncode == 0 and b"Traceback" not in q.stdout + q.stderr else None
    if F is None: raise RuntimeError("the fault hunt itself failed: " + (q.stdout + q.stderr)[-900:].decode("utf8", "replace"))
    r = []
    for n, v in F.items():
        for k, words in SAY.items():
            x = v.get(k, 0)
            if x and x > max(LIMIT.get(k, 0), allow.get("limits", {}).get(f"{n}.{k}", 0)): r.append(dict(view=n, what=words.format(x), kind=k, at=v.get({"open_edges": "open_at", "shading": "shading_at", "uneven_pct": "uneven_at", "inside_seen": "inside_at", "needles": "needles_at", "seam_cm": "seam_at", "smear_cm2": "smear_at"}.get(k, ""), [])[:3], mm2=0))
        for m, k in v.get("flicker", {}).items(): r.append(dict(view=n, what=f"flickers against {m} (z-fighting)", kind="flicker", at=k, mm2=0))
        if v.get("floats_cm", 0) > allow.get("floats", .12): r.append(dict(view=n, what=f"floats {v['floats_cm']} cm from everything else", kind="floats", at=[], mm2=0))
        for m in v.get("ghost", []): r.append(dict(view=n, what=f"its thick clear wall doubles the print of {m}", kind="ghost", at=[], mm2=0))
    if not allow.get("pocket"):
        cm3 = leaks(out / "space.npz")
        if cm3: r.append(dict(view="the whole model", what=f"HOLE: air leaks into {cm3} cm3 of it through a narrow gap", kind="leak", at=[], mm2=0))
    return r

def look(glb, out):
    """The sheets for the look by eye: every part alone, shaded, from all round, above, below and down inside. One sheet per part."""
    out = Path(out); subprocess.run(["blender", "-b", "-P", str(HERE / "blender_faults.py"), "--", str(glb), str(out), "pictures"], check=True, capture_output=True, timeout=3600); S = []
    for part in sorted({f.name.split("__")[0] for f in out.glob("*__*.png")}):
        t = [cv2.imread(str(f)) for f in sorted(out.glob(f"{part}__*.png"))]; names = [f.stem.split("__")[1] for f in sorted(out.glob(f"{part}__*.png"))]
        for i, n in zip(t, names): cv2.putText(i, n, (8, 24), 0, .7, (0, 0, 200), 2)
        t += [np.full_like(t[0], 255)] * (-len(t) % 5); f = out / f"look_{part}.jpg"; cv2.imwrite(str(f), np.vstack([np.hstack(t[i:i + 5]) for i in range(0, len(t), 5)])); S.append(f)
    return S

def pictures(glb, out, lining="", oneside="", allow=None):
    out = Path(out); subprocess.run(["blender", "-b", "-P", str(HERE / "blender_hunt.py"), "--", str(glb), str(out), lining, oneside], check=True, capture_output=True, timeout=900); j = json.loads((out / "views.json").read_text()); mm2 = (j["cm_per_px"] * 10) ** 2; found, tiles = [], []
    for f in j["views"]:
        im = cv2.imread(str(out / f)); s = spots(im, mm2, f.startswith("el-")); found += [dict(view=f[:-4], what=w, at=p, mm2=a) for w, p, a in s]
        for w, p, a in s: cv2.circle(im, p, 45, (255, 255, 255), 6)
        if s: tiles.append(cv2.resize(im, (460, 460), interpolation=cv2.INTER_AREA))
    if tiles: tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 4); cv2.imwrite(str(out / "found.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    if any(k > 0 for k in (allow or {}).get("tunnels", {}).values()): per = {}; [per.setdefault(x["view"], []).append(x) for x in found if x["what"] == "hole"]; found = [x for x in found if not (x["what"] == "hole" and len(per[x["view"]]) == 1)]      # its real hole, once per view
    found += faults(glb, out, allow)
    (out / "hunt.json").write_text(json.dumps(found, indent=1)); return found, len(j["views"])

if __name__ == "__main__" and sys.argv[1] == "look": print("\n".join(map(str, look(*sys.argv[2:4])))); sys.exit()
if __name__ == "__main__": A = sys.argv[1:]; rec = next((json.loads(Path(x).read_text()) for x in A if x.endswith(".json")), {}); A = [x for x in A if not x.endswith(".json")]; f, n = pictures(*A[:4], allow=rec.get("hunt", rec)); print(n, "views,", len(f), "spots"); [print(" ", x) for x in f[:20]]; sys.exit(bool(f))
