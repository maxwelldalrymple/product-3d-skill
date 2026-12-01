"""A clear bottle with a lid (shakers, tumblers, jars): see-through, so a photo can't be wrapped on it. The walls, thread, lid and liner are solids measured from the brand's photos, and the print is real
shapes wrapped round the bottle (the brand's own vector logo where there is one), so it is sharp at any size. Used by contents.py, kind `clear_bottle`; every number is in the recipe, in cm."""
import re
import cv2, numpy as np

def svg_paths(f, n=24):
    """Every closed outline in an .svg's paths, as [(x, y) …] lists (absolute M L H V C Z only, which is what design tools write)."""
    out = []
    for d in re.findall(r'\sd="([^"]+)"', open(f).read()):
        cur, start, ring = (0, 0), (0, 0), []
        for c, a in re.findall(r"([MLHVCZ])([^MLHVCZ]*)", d):
            v = [float(x) for x in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", a)]
            if c == "M": ring = [(v[0], v[1])]; cur = start = ring[0]; v = v[2:]; c = "L"
            if c == "L": pts = list(zip(v[::2], v[1::2])); ring += pts; cur = pts[-1] if pts else cur
            elif c == "H":
                for x in v: cur = (x, cur[1]); ring.append(cur)
            elif c == "V":
                for y in v: cur = (cur[0], y); ring.append(cur)
            elif c == "C":
                for i in range(0, len(v), 6):
                    p = np.array([cur, v[i:i + 2], v[i + 2:i + 4], v[i + 4:i + 6]]); t = np.linspace(0, 1, n + 1)[1:, None]; q = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t ** 3 * p[3]; ring += [tuple(x) for x in q.tolist()]; cur = tuple(p[3])
            elif c == "Z":
                r = [q for i, q in enumerate(ring) if i == 0 or np.hypot(q[0] - ring[i - 1][0], q[1] - ring[i - 1][1]) > 1e-4]
                if len(r) > 2 and np.hypot(r[0][0] - r[-1][0], r[0][1] - r[-1][1]) < 1e-4: r = r[:-1]
                if len(r) > 2: out.append(r)
                ring, cur = [], start
    return out

def untangle(ring):
    """A drawn outline may cross itself by a hair (one logo's A does, at its bar), and filling it then paints the wrong side: cut it at every crossing and keep the big loop."""
    P = [np.array(p, float) for p in ring]
    while True:
        n = len(P); hit = None
        for i in range(n):
            a, b = P[i], P[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1: continue
                c, d = P[j], P[(j + 1) % n]; r, s = b - a, d - c; den = r[0] * s[1] - r[1] * s[0]
                if abs(den) < 1e-12: continue
                t, u = ((c - a)[0] * s[1] - (c - a)[1] * s[0]) / den, ((c - a)[0] * r[1] - (c - a)[1] * r[0]) / den
                if 1e-9 < t < 1 - 1e-9 and 1e-9 < u < 1 - 1e-9: hit = (i, j, a + t * r); break
            if hit: break
        if not hit: return [tuple(p) for p in P]
        i, j, x = hit; one, two = [x] + P[i + 1:j + 1], P[:i + 1] + [x] + P[j + 1:]; area = lambda q: abs(sum(q[k][0] * q[(k + 1) % len(q)][1] - q[(k + 1) % len(q)][0] * q[k][1] for k in range(len(q)))) / 2; P = one if area(one) > area(two) else two

def rounded(pts, n=10):
    """A profile through corner points [(r, y, radius) …], each corner rounded by its radius."""
    out = []
    for i, (x, y, r) in enumerate(pts):
        p = np.array([x, y], float)
        if i in (0, len(pts) - 1) or r <= 0: out.append(p); continue
        a, b = np.array(pts[i - 1][:2], float) - p, np.array(pts[i + 1][:2], float) - p; la, lb = np.linalg.norm(a), np.linalg.norm(b); a, b = a / la, b / lb; th = np.arccos(np.clip(a @ b, -1, 1)); t = min(r / np.tan(th / 2), la * .5, lb * .5); r = t * np.tan(th / 2); c = p + (a + b) / np.linalg.norm(a + b) * r / np.sin(th / 2); s, e = p + a * t - c, p + b * t - c; A, B = np.arctan2(s[1], s[0]), np.arctan2(e[1], e[0]); D = (B - A + np.pi) % (2 * np.pi) - np.pi
        out += [c + r * np.array([np.cos(A + D * k), np.sin(A + D * k)]) for k in np.linspace(0, 1, n)]
    return np.array(out)

def dense(p, step=.04):
    q = [p[0]]
    for a, b in zip(p[:-1], p[1:]): k = max(1, int(np.ceil(np.hypot(*(b - a)) / step))); q += [a + (b - a) * t for t in np.linspace(0, 1, k + 1)[1:]]
    return np.array(q)

def walls(rec, out, w=240):
    """The bottle as one closed wall: outside from the middle of its base up to the rim, inside back down. The thread is a real spiral."""
    T = rec.get("thread"); fine = lambda p: np.vstack([dense(q, .035 if T and q[:, 1].min() > T["y0"] - .6 else .3)[k > 0:] for k, q in enumerate(np.split(np.repeat(p, 2, 0)[1:-1], len(p) - 1))]); o = fine(rounded(rec["outside"])); i = dense(rounded(rec["inside"]), .3); P = np.vstack([o, i[::-1]]); n_o = len(o); th = np.linspace(0, 2 * np.pi, w, endpoint=False); R, Y = np.repeat(P[:, :1], w, 1), np.repeat(P[:, 1:], w, 1)
    if T:
        y0, pitch, turns, high, half = T["y0"], T["pitch"], T["turns"], T["high"], T["half"]; on = (np.arange(len(P)) < n_o) & (P[:, 0] > T["min_r"]) & (P[:, 1] > y0 - 1) & (P[:, 1] < y0 + pitch * turns + 1)
        for k in range(int(np.ceil(turns)) + 1):
            a = k + th / (2 * np.pi); yc = y0 + pitch * a; fade = np.clip(np.minimum(a, turns - a) / .12, 0, 1); fade = fade * fade * (3 - 2 * fade); R += on[:, None] * fade[None] * high * np.maximum(0, 1 - ((Y - yc[None]) / half) ** 2)
    V = np.stack([R * np.sin(th)[None], Y, R * np.cos(th)[None]], -1); V[0, :, [0, 2]] = 0; V[-1, :, [0, 2]] = 0; np.savez(out / "wall.npz", V=V.reshape(-1, 3), w=w)

def steel(out, size=(1024, 2048), seed=3):
    """Brushed steel: fine streaks running round the part (the texture runs round it left to right), and the roughness that goes with them."""
    rng = np.random.default_rng(seed); n = rng.normal(0, 1, size).astype(np.float32); n = np.hstack([n] * 3); n = cv2.blur(n, (301, 1)); n = cv2.GaussianBlur(n, (0, 0), sigmaX=20, sigmaY=.3)[:, size[1]:2 * size[1]]; n /= n.std(); g = np.clip(172 + 4 * n, 0, 255); cv2.imwrite(str(out / "steel.png"), np.repeat(g[..., None], 3, 2).astype(np.uint8))

def mark(rec, height, stretch=1.0):
    """The brand's logo from its .svg, scaled so its first letter is `height` tall: [(x, y) …] outlines with the first letter's right foot at x = 0, its foot at y = 0; the ® is drawn at the size it has on the product."""
    R = [untangle(r) for r in svg_paths(rec["logo"])]; A = np.array(R[0]); s = height / np.ptp(A[:, 1]); x0, y0 = A[:, 0].max(), A[:, 1].max(); f = lambda r: [((x - x0) * s * stretch, (y0 - y) * s) for x, y in r]
    letters = [f(r) for r in R if np.array(r)[:, 0].max() < 116]; return letters, s

def ring(x, y, r0, r1, n=72): t = np.linspace(0, 2 * np.pi, n, endpoint=False); return [[(x + r * np.cos(a), y + r * np.sin(a)) for a in t] for r in (r0, r1)]

def build(rec, out):
    walls(rec, out); steel(out); P = [dict(kind="surface", name="bottle", file="wall.npz", material="clear")]
    for q in rec["solids"]:                                                               # lid, liner, plug, drink, foam: each a closed profile turned round the middle
        p = dense(rounded(q["profile"], 12), .12) if not q.get("loop") else rounded(q["profile"] + q["profile"][:1], 8); P.append(dict(kind="lathe", name=q["name"], profile=p.tolist(), material=q["material"], uv=q["material"] == "steel", sides=240))
    m = rec["mark"]; L, s = mark(rec, m["height"], m.get("stretch", 1)); cx, cy, rr = m["reg"]; items = [dict(rings=[[(x + m["x"], y + m["y"]) for x, y in r] for r in L]), dict(rings=ring(cx, cy, rr, rr * .76)), dict(text="R", size=rr * 1.25, bold=True, at=(cx, cy - rr * .44), align="CENTER")]
    P.append(dict(kind="wrap", name="print", items=items, radius=m["radius"], thick=.008, material="ink")); g = rec.get("scale")
    if g:                                                                                 # the measuring scale, on the far side: line positions from the photo
        it = []; box = lambda x0, x1, y, t: [[(x0, y - t / 2), (x1, y - t / 2), (x1, y + t / 2), (x0, y + t / 2)]]; R = m["radius"]; arc = lambda deg: np.radians(deg) * R
        for q in g["columns"]:
            for y, txt in q["major"]:
                it.append(dict(rings=box(arc(q["from"]), arc(q["to"]), y, .045)))
                if txt: it.append(dict(text=txt, size=q["size"], at=(arc((q["from"] + q["to"]) / 2) + q.get("dx", 0), y - q["size"] * .95), align="CENTER"))
            for y in q["minor"]: it.append(dict(rings=box(arc(q["mfrom"]), arc(q["mto"]), y, .03)))
        P.append(dict(kind="wrap", name="scale", items=it, radius=R, thick=.008, material="scale_ink"))
    t = rec.get("lid_mark")
    if t: L2, s2 = mark(rec, t["height"]); cx, cy, rr = t["reg"]; P.append(dict(kind="wrap", name="lid_print", flat=t["y"], items=[dict(rings=[[(x + t["x"], y + t["z"]) for x, y in r] for r in L2]), dict(rings=ring(cx, cy, rr, rr * .74)), dict(text="R", size=rr * 1.3, bold=True, at=(cx, cy - rr * .46), align="CENTER")], thick=.006, material="lid_ink"))
    # thick_cm is how far a viewer shifts what is seen through the wall; a bottle's thin wall hardly shifts it, and a bigger value doubles the print on the near side
    c = rec["colours"]; lin = lambda v: [float(((x / 255 + .055) / 1.055) ** 2.4) if x > 10 else x / 255 / 12.92 for x in v]
    M = dict(clear=dict(color=(1, 1, 1), rough=rec.get("rough", .03), through=1.0, ior=1.52, tint=rec["clear"], tint_cm=1.0, thick_cm=rec.get("bend", .008)), steel=dict(texture="steel.png", metal=1.0, rough=.3, aniso=.75), plug=dict(color=lin((176, 176, 176)), metal=1.0, rough=.28), ink=dict(color=lin(c["ink"]), rough=.55), scale_ink=dict(color=lin(c["scale"]), rough=.6), lid_ink=dict(color=lin(c["lid_ink"]), rough=.6), liner=dict(color=lin(c["liner"]), rough=.6))
    for k in ("drink", "foam"):
        if k in c: M[k] = dict(color=lin(c[k]), rough=.18 if k == "drink" else .85)
    return dict(parts=P, materials=M)
