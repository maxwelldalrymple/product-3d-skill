"""What comes inside a pack: scoops, softgels, an open box of sticks. Shapes are measured from the brand's photos; print is the real photo. Reads RECIPE.json, writes parts.json
(for blender_parts.py) and its textures. How to make a recipe: recipes/contents.md. Usage: contents.py RECIPE.json OUT_DIR      (cm; x right, y up, z forward)"""
import json, sys
from pathlib import Path
import cv2, numpy as np
import bottle

def arc(cx, cy, r, a0, a1, n=12): t = np.radians(np.linspace(a0, a1, n)); return [(cx + r * np.cos(x), cy + r * np.sin(x)) for x in t]
def circle(x, z, r, n=64): return [(x + r * np.cos(t), z + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
def spline(pts, n=60):
    """Smooth curve through points (x increasing), without overshoot."""
    x, y = np.array(pts, float).T; d = np.diff(y) / np.diff(x); m = np.r_[d[0], np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0), d[-1]]; X = np.linspace(x[0], x[-1], n); i = np.clip(np.searchsorted(x, X, "right") - 1, 0, len(x) - 2); h = x[i + 1] - x[i]; t = (X - x[i]) / h
    return X, y[i] * (2 * t ** 3 - 3 * t ** 2 + 1) + h * m[i] * (t ** 3 - 2 * t ** 2 + t) + y[i + 1] * (-2 * t ** 3 + 3 * t ** 2) + h * m[i + 1] * (t ** 3 - t ** 2)

def cup(outer, wall, rim=None):
    """Closed wall of a cup from its outer profile [(r, y) …] (bottom centre to rim): outside up, over a rounded rim, inside down."""
    o = np.array(outer, float); d = np.gradient(o, axis=0); n = np.stack([d[:, 1], -d[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; i = o - n * wall; i[:, 0] = np.maximum(i[:, 0], 0); i[0] = (0, o[0, 1] + wall); r, y = o[-1]; i[-1] = (r - wall, y)
    return o.tolist() + arc(r - wall / 2, y, wall / 2, 0, 180, 9)[1:-1] + i[::-1].tolist()

def handle(xs, ws, inner_r, end_bulge, corner):
    """Outline of a handle seen from above: from the bowl's wall (an arc, so nothing sticks into the bowl) out to a softly rounded end."""
    X, W = spline(list(zip(xs, ws)), 90); w1, x1 = W[-1], X[-1]; side = list(zip(X, W)); c = corner; end = [(x1 - c + c * np.sin(t), w1 - c + c * np.cos(t)) for t in np.linspace(0, np.pi / 2, 10)]; z = np.linspace(w1 - c, -(w1 - c), 24); tip = [(x1 + end_bulge * (1 - (v / (w1 - c)) ** 2), v) for v in z]
    top = [p for p in side if p[0] < x1 - c] + end + tip[1:-1]; bot = [(x, -v) for x, v in reversed([p for p in side if p[0] < x1 - c] + end)]; a = np.arcsin(min(.98, W[0] / inner_r)); root = [(inner_r * np.cos(t), inner_r * np.sin(t)) for t in np.linspace(-a, a, 24)]; top = [p for p in top if np.hypot(*p) > inner_r + .02]; bot = [p for p in bot if np.hypot(*p) > inner_r + .02]; return fillet(root + top + bot, (len(root), 0), FILLET)

FILLET = .4

def fillet(ring, at, r):
    """Round the corners just before these places in a ring: the rounded edge of a plate folds over itself in a sharp one (a printed scoop's handle, where it meets the bowl)."""
    R = [np.array(p, float) for p in ring]; n = len(R); c = [(R[i % n] + R[i - 1]) / 2 for i in at]; out = []
    for i, p in enumerate(R):
        for j, q in zip(at, c):
            if i == j % n:
                a = next(R[(i - k) % n] for k in range(1, n) if np.hypot(*(R[(i - k) % n] - q)) > r); b = next(R[(i + k) % n] for k in range(n) if np.hypot(*(R[(i + k) % n] - q)) > r); out += list(bottle.rounded([[*a, 0], [*q, .2], [*b, 0]], 7)[1:-1])
        if all(np.hypot(*(p - q)) > r for q in c): out.append(p)
    return [tuple(p) for p in out]

def scoop_bowl(r, depth, n=2.3):
    t = np.linspace(0, np.pi / 2, 60); return [(r * np.sin(x) ** (2 / n), -depth * np.cos(x) ** (2 / n)) for x in t]

def build_printed_scoop(rec, out):
    r, L = rec["bowl_r"], rec["length"]; P = []; wall = .13; P.append(dict(kind="lathe", name="bowl", profile=cup(scoop_bowl(r, rec["depth"]), wall), material="plastic")); h = [tuple(p) for p in rec["handle"]]; x0 = h[0][0]; ring = handle([p[0] for p in h], [p[1] for p in h], r - wall * .55, rec["end_bulge"], .1); hx, hr = rec["hole"]
    im = cv2.imread(str(Path(rec["src"]) / rec["print"]["photo"]), -1); W, H = 2048, 512; box = rec["print"]["box"]; dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]]); fl = cv2.warpPerspective(im[..., :3], cv2.getPerspectiveTransform(np.float32(rec["print"]["corners"]), dst), (W, H), flags=cv2.INTER_CUBIC); g = cv2.GaussianBlur(fl, (0, 0), 2).astype(np.float32); lum = g.min(2)
    ink = np.zeros((H, W), np.float32); x0p, y0p, x1p, y1p = (np.array(rec["print"]["area"]) * [W, H, W, H]).astype(int); sub = lum[y0p:y1p, x0p:x1p]; lo, hi = np.percentile(sub, 40), np.percentile(sub, 99.3); ink[y0p:y1p, x0p:x1p] = np.clip((sub - (lo + .38 * (hi - lo))) / (.24 * (hi - lo)), 0, 1); col = np.array(rec["colour_bgr"], np.float32); tex = col * (1 - ink[..., None]) + np.array([214, 222, 216], np.float32) * ink[..., None]; cv2.imwrite(str(out / "handle.png"), tex.clip(0, 255).astype(np.uint8))
    P.append(dict(kind="plate", name="handle", outline=ring, holes=[circle(hx, 0, hr)], thick=.2, bevel=.05, y=.0, material="plastic", top_material="print", uv_box=box)); lin = lambda b: [float(((v / 255 + .055) / 1.055) ** 2.4) for v in b[::-1]]
    return dict(parts=P, materials=dict(plastic=dict(color=lin(rec["colour_bgr"]), rough=.42), print=dict(texture="handle.png", rough=.42)))

def build_ribbed_scoop(rec, out):
    r, r2, h1, h2, wall = rec["collar_r"], rec["cup_r"], rec["collar_h"], rec["cup_h"], .1; b = .38; o = [(0, -h2)] + [(x, -h2) for x in np.linspace(.1, r2 - b - .06, 10)] + [(r2 - b - .06 + b * np.sin(t), -h2 + b - b * np.cos(t)) for t in np.linspace(0, np.pi / 2, 14)][1:] + [(r2 - .06 + .06 * v, -h2 + b + (h2 - h1 - b - .1) * v) for v in np.linspace(.1, 1, 10)] + [(r2 + (r - r2) * (3 * v * v - 2 * v ** 3), -h1 - .1 + .1 * v) for v in np.linspace(.1, 1, 8)] + [(r + .02 * v, -h1 + h1 * v) for v in np.linspace(.1, 1, 12)]
    P = [dict(kind="lathe", name="cup", profile=cup(o, wall), material="plastic")]; w0, w1, L = rec["handle_w"][0] / 2, rec["handle_w"][1] / 2, rec["length"] - r; ring = handle([r * .75, L * .5, L], [w0, (w0 + w1) / 2, w1], r - wall * .5, 0, w1 * .96); P.append(dict(kind="plate", name="handle", outline=ring, thick=.13, bevel=.04, y=-.1, material="plastic"))
    def bar(nm, f0, f1, x0, x1, hw): P.append(dict(kind="plate", name=nm, outline=[(x0, f0 - hw), (x1, f1 - hw), (x1 + hw, f1), (x1, f1 + hw), (x0, f0 + hw)], thick=.16, bevel=.03, y=-.04, material="plastic"))
    bar("rib", 0, 0, r + .05, L - .9, .045); bar("edge_a", w0 - .07, w1 - .07, r * .98, L - w1 * .9, .05); bar("edge_b", -(w0 - .07), -(w1 - .07), r * .98, L - w1 * .9, .05)
    return dict(parts=P, materials=dict(plastic=dict(color=(.86, .87, .88), rough=.32, through=.35, ior=1.49)))

def build_softgel(rec, out):
    """A soft capsule: straight sides, round ends, a fine seam. Pale oil in the middle, amber where the gelatin is thick (the ends) or seen edge-on (the rim)."""
    L, D = rec["length"] / 2, rec["diameter"] / 2; w = 160; s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 180)); ax = s * L; rr = D * np.maximum(0, 1 - np.abs(s) ** rec["blunt"]) ** .5; th = np.linspace(0, 2 * np.pi, w, endpoint=False); ridge = lambda a: np.exp(-((np.angle(np.exp(1j * (th - a)))) / .1) ** 2); seam = .001 * (ridge(0) + ridge(np.pi)); R = rr[:, None] + seam[None] * np.minimum(1, rr[:, None] / D * 1.2)
    V = np.stack([np.broadcast_to(ax[:, None], R.shape), R * np.sin(th)[None], R * np.cos(th)[None]], -1); V[0, :, 1:] = V[-1, :, 1:] = 0; U = np.stack([np.broadcast_to((s[:, None] + 1) / 2, R.shape), np.broadcast_to(th[None] / 2 / np.pi, R.shape)], -1); np.savez(out / "softgel.npz", V=V.reshape(-1, 3), w=w, UV=U.reshape(-1, 2))
    W = 512; x = np.abs(np.linspace(-1, 1, W)); e = np.clip((x - rec["amber_from"]) / (1 - rec["amber_from"]), 0, 1); e = (e * e * (3 - 2 * e))[None, :, None]; tex = np.array([255, 255, 255.0]) * (1 - e) + np.array(rec["amber_rgb"], float) * e; cv2.imwrite(str(out / "gel.png"), np.repeat(tex, 64, 0)[..., ::-1].clip(0, 255).astype(np.uint8))
    return dict(parts=[dict(kind="surface", name="softgel", file="softgel.npz", material="oil")], materials=dict(oil=dict(texture="gel.png", rough=rec.get("rough", .04), through=1.0, ior=rec.get("ior", 1.42), tint=rec["tint"], tint_cm=rec["tint_cm"], thick_cm=rec["diameter"], sheen=rec["rim"], sheen_rough=rec.get("rim_rough", .4))))

def build_open_box(rec, out):
    W, H, D = rec["box_cm"]; c = rec["across"]; rows = rec["deep"]; rng = np.random.default_rng(4); at = []; sw, sl = rec["stick_cm"]
    for k in range(rec["count"]):
        i, j = k % c, k // c; x = (i - (c - 1) / 2) * (W - .28) / c * .985 + rng.uniform(-.015, .015); z = (D / 2 - .92) - j * (D - 1.84) / max(1, rows - 1); at.append((float(x), float(H + rec["above"] - sl + rng.uniform(-.28, .12)), float(z), float(rng.uniform(-.25, .25)), float(rng.uniform(-1.2, 1.2)), float(rng.uniform(-.2, .2))))
    return dict(parts=[dict(kind="glb", name="box", file=rec["box"], open_top=True, wall=.06, inside="board"), dict(kind="glb", name="stick", file=rec["stick"], at=at)], materials=dict(board=dict(color=(.72, .70, .68), rough=.9)))

def build_clear_bottle(rec, out): return bottle.build(rec, out)

def main():
    rec = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); (out / "parts.json").write_text(json.dumps(globals()["build_" + rec["kind"]](rec, out)))

if __name__ == "__main__": main()
