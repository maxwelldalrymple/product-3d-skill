"""Pictures and video of a product in, checked digital twin out. No GPU, no AI guesses, no API: the Mac's own Vision framework cuts out and
reads, the shape comes from the outline, the label is the real photo. Sides nobody photographed are left plain and listed as unseen.
Usage: twin.py SRC_DIR OUT_DIR [--shape auto|round|tube|box|pouch] [--height-cm H] [--front FILE] [--back FILE]
Writes model.glb (1:1), model_far.glb (slightly bolder ink, used when the product is small on screen), label_front.png (for
label_patch.py), twin.json (everything read, chosen, measured and checked), status.json (progress), checks/*.png."""
import argparse, hashlib, json, re, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np
import crisp, hunt, skin
from skin import edges
from build_tube_glb import write_glb
from label_score import score, words
from readable import read, text_of

HERE = Path(__file__).parent
CUT = HERE / "bin" / "cutout"
VIDEO, IMAGE = {".mp4", ".mov", ".webm", ".m4v"}, {".jpg", ".jpeg", ".png", ".webp"}

def ensure_cut():
    src = HERE / "cutout.swift"
    if not CUT.exists() or CUT.stat().st_mtime < src.stat().st_mtime:
        CUT.parent.mkdir(exist_ok=True); subprocess.run(["swiftc", "-O", str(src), "-o", str(CUT)], check=True)

def frames_of(video, d, want=14):
    """The sharpest frame of each stretch of the video."""
    n = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout or 0)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"fps={min(8, max(1, 90 / max(n, 1)))}", "-q:v", "2", str(d / f"{video.stem}_%03d.jpg")], check=True)
    fs = sorted(d.glob(f"{video.stem}_*.jpg")); sharp = [cv2.Laplacian(cv2.imread(str(f), 0), cv2.CV_64F).var() for f in fs]; keep = []
    for chunk in np.array_split(np.arange(len(fs)), min(want, len(fs))): keep.append(fs[max(chunk, key=lambda i: sharp[i])])
    return keep

def mask_for(path, im):
    """A plain, even background is cut by colour (exact edges); anything else by Vision."""
    h, w = im.shape[:2]; b = max(2, min(h, w) // 60)
    rim = np.concatenate([im[:b].reshape(-1, 3), im[-b:].reshape(-1, 3), im[:, :b].reshape(-1, 3), im[:, -b:].reshape(-1, 3)]).astype(int); bg = np.median(rim, 0)
    if (np.abs(rim - bg).max(1) < 10).mean() > .93:
        near = (np.abs(im.astype(int) - bg).max(1 if im.ndim == 2 else 2) <= 10).astype(np.uint8)
        pad = cv2.copyMakeBorder(near, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1); ff = pad.copy(); cv2.floodFill(ff, None, (0, 0), 2)
        m = (ff[1:-1, 1:-1] != 2).astype(np.uint8) * 255; how = "plain background"
    else:
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([str(CUT), str(path), f"{d}/m.png"], capture_output=True)
            if r.returncode: return None, "nothing stands out"
            m = cv2.resize(cv2.imread(f"{d}/m.png", 0), (w, h)); m = (m > 127).astype(np.uint8) * 255; how = "Vision cut-out"
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None, "empty"
    m = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8) * 255
    c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); m = np.zeros_like(m); cv2.drawContours(m, c, -1, 255, -1); return m, how

def upright(im, m):
    """Turn a slightly tilted product straight, then crop to it."""
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(cv2.findNonZero(m)); a = ang if rw < rh else ang - 90
    if .8 < abs(a) < 30 and max(rw, rh) / max(1, min(rw, rh)) > 1.25:
        h, w = m.shape; M = cv2.getRotationMatrix2D((cx, cy), a, 1); n = int(np.hypot(h, w)); M[:, 2] += [n / 2 - cx, n / 2 - cy]
        im, m = cv2.warpAffine(im, M, (n, n), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(m, M, (n, n))
        m = (m > 127).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(m); return im[y:y + h, x:x + w].copy(), m[y:y + h, x:x + w].copy()

def study(path, d):
    im = cv2.imread(str(path))
    if im is None: return None
    m, how = mask_for(path, im)
    if m is None or (m > 0).mean() < .02: return None
    # running off the left or right edge means part of it is missing; touching top and bottom is just a tight crop
    edge = float(max((m[:, :3] > 0).any(1).mean(), (m[:, -3:] > 0).any(1).mean()))
    ci, cm = upright(im, m); f = d / f"cut_{path.stem}.png"; cv2.imwrite(str(f), np.where(cm[..., None] > 0, ci, 255).astype(np.uint8))
    r = read([f])[0]; ls = [l for l in r["lines"] if l["conf"] > .3]
    return dict(file=str(path), how=how, im=ci, mask=cm, lines=ls, words=words("\n".join(l["text"] for l in ls)), h=cm.shape[0], aspect=cm.shape[1] / cm.shape[0], cut_off=round(edge, 3),
                big=max((l["h"] for l in ls), default=0), solid=float((cm > 0).sum() / max(1, cv2.contourArea(cv2.convexHull(cv2.findNonZero(cm))))), sharp=float(cv2.Laplacian(cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))

def overlap(a, b):
    A, B = set(a), set(b); return len(A & B) / max(1, min(len(A), len(B)))

def choose(pics, front=None, back=None):
    named = lambda f: next((p for p in pics if Path(p["file"]).name == Path(f).name), None)
    ok = [p for p in pics if p["cut_off"] < .35 and p["solid"] > .8 and p["h"] >= 200 and p["words"]]
    if not ok: raise SystemExit("no picture shows the whole product with readable print; add one with the product fully in frame")
    # listings mix in other designs and lifestyle shots: take the design most pictures agree on (same words, same outline), then its biggest, widest view
    votes = lambda p: sum(abs(q["aspect"] / p["aspect"] - 1) < .12 and overlap(q["words"], p["words"]) > .6 for q in ok)
    f = named(front) if front else max(ok, key=lambda p: (min(votes(p), 4), round(p["big"] * min(p["h"], 2000) / 8), p["aspect"], p["sharp"]))
    if f is None: raise SystemExit(f"front picture {front} isn't in the set")
    same = [p for p in ok if p is not f and abs(p["aspect"] / f["aspect"] - 1) < .12]
    b = named(back) if back else max((p for p in same if len(p["words"]) >= 6 and overlap(p["words"], f["words"]) < .45), key=lambda p: (len(p["words"]), p["h"]), default=None)
    side = max((p for p in ok if p is not f and p is not b and p["aspect"] < f["aspect"] * .85 and overlap(p["words"], f["words"]) < .7), key=lambda p: p["h"], default=None)
    return f, b, side

def guess_shape(im, m):
    L, R = edges(m); H = len(L); a = (R - L).astype(float); fill = (m > 0).mean()
    top, low = a[int(H * .12):int(H * .3)].mean(), a[int(H * .7):int(H * .88)].mean()
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float); rows = range(int(H * .3), int(H * .7), max(1, H // 120)); W = m.shape[1]
    prof = np.array([[g[y, int(L[y] + a[y] * t)] for t in (.03, .08, .5)] for y in rows if a[y] > 20]); rim = np.median(prof[:, :2].mean(1) / (prof[:, 2] + 1)) if len(prof) else 1
    if top / low > 1.22 or low / top > 1.4: return "tube", "wide flat end, narrow end"
    if fill > .965: return ("round", "straight sides that darken at the edges") if rim < .9 else ("box", "straight sides, evenly lit")
    return "round", "curved outline"

def cap_row(im, m, wide_top):
    """Where the cap starts: the strongest colour change in the last third (from the narrow end)."""
    H = len(m); L, R = edges(m); lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(float)
    row = np.array([np.median(lab[y, (L[y] + R[y]) // 2 - max(2, (R[y] - L[y]) // 4):(L[y] + R[y]) // 2 + max(2, (R[y] - L[y]) // 4)], 0) for y in range(H)])
    if not wide_top: row = row[::-1]
    k = max(4, H // 60); lo, hi = int(H * .62), H - 2 * k
    d = np.array([np.linalg.norm(row[y:y + k].mean(0) - row[y - k:y].mean(0)) for y in range(lo, hi)]); y = lo + int(np.argmax(d)) if len(d) and d.max() > 12 else int(H * .88)
    return y if wide_top else H - y

def plain(im, m):
    """The product with its print taken off (for a side nobody photographed): each height keeps its own body colour."""
    out = im.copy(); L, R = edges(m)
    for y in range(len(m)):
        if R[y] - L[y] > 4: out[y, L[y]:R[y] + 1] = np.median(im[y, L[y]:R[y] + 1], 0)
    return cv2.GaussianBlur(out, (0, 0), sigmaX=1, sigmaY=max(1, len(m) / 60))

def build(front, back, side, shape, depth_ratio=None, depth_how=None, no_level=False, rim=.94, lid=0.0):
    fi, fm = front["im"], front["mask"]; H, W = fm.shape; half, mid, r0, r1 = skin.outline(fm); n_exp = (12.0 if back else 60.0) if shape == "box" else 2.0
    if shape == "round" and not back:                                                     # a straight wall is straight: a pixel or two of cut-out wobble would catch the light as a ring
        w = (H // 18) | 1; pad = np.pad(half, w // 2, mode="edge"); med = np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=-1); med = cv2.GaussianBlur(med.reshape(-1, 1), (1, w), 0, borderType=cv2.BORDER_REPLICATE).ravel(); flat = np.abs(np.gradient(med)) < .06; near = np.abs(med - half) < max(1.5, H / 650); in_ = np.zeros(H, bool); in_[r0 + H // 20:r1 - H // 20] = True
        k = cv2.erode((flat & near & in_).astype(np.uint8).reshape(-1, 1), np.ones((w, 1), np.uint8)).ravel().astype(np.float32); k = cv2.GaussianBlur(k.reshape(-1, 1), (1, w), 0).ravel(); half = half * (1 - k) + med * k
    bi = cv2.resize(back["im"], (W, H), interpolation=cv2.INTER_LANCZOS4) if back else plain(fi, fm)
    if side is not None:
        sm = cv2.resize(side["mask"], (max(2, int(side["mask"].shape[1] * H / side["h"])), H), interpolation=cv2.INTER_NEAREST); depth = np.maximum(1, skin.outline(sm)[0]); how = "side photo"
    elif shape == "tube":
        wide_top = half[int(H * .12):int(H * .3)].mean() > half[int(H * .7):int(H * .88)].mean(); depth = skin.tube_depth(half, cap_row(fi, fm, wide_top), r0, r1, wide_top, H * .0055); how = "tube: round at the cap, straight wedge to a flat crimp (no side photo, so the thickness is estimated)"
    elif shape == "box": depth = np.full(H, half.max() * (depth_ratio or .55)); how = depth_how or "estimated (no side photo)"
    elif shape == "pouch":                                                                # a stand-up pouch: flat sealed top, filling out down to its gusseted base
        y = np.linspace(0, 1, H); t = np.clip((y - .13) / .62, 0, 1); d = (depth_ratio or .38) * t * t * (3 - 2 * t); d *= np.sqrt(np.clip(1 - np.clip((y - .955) / .06, 0, 1) ** 2, 0, 1)); depth = np.maximum(H * .004, half.max() * d); how = depth_how or "estimated (no side photo)"
    elif shape == "stick":                                                                # a stick pack: a flat crimp at both ends, a filled pillow between
        y = np.linspace(0, 1, H); t = np.clip(np.minimum(y - .045, .955 - y) / .13, 0, 1); depth = np.maximum(H * .0012, half.max() * (depth_ratio or .42) * np.sin(t * np.pi / 2) ** .75); how = depth_how or "estimated (no side photo)"
    else: depth = half.copy(); how = "round"
    if n_exp == 2 and shape in ("round", "tube") and not no_level:                                        # the strongest level line (a cap's edge) shows how far the camera was from level
        wide_top = shape != "tube" or wide_top; y_c = int(np.clip(cap_row(fi, fm, wide_top), r0 + 5, r1 - 5)); kf = skin.sag(fi, half, mid, y_c); kb = skin.sag(bi, half, mid, y_c) if back else 0.0
        if abs(kf) > .8 or abs(kb) > .8:
            fm = (skin.level(np.repeat(fm[..., None], 3, 2), half, mid, depth, y_c, kf)[..., 0] > 127).astype(np.uint8) * 255; fi, bi = skin.level(fi, half, mid, depth, y_c, kf), skin.level(bi, half, mid, depth, y_c, kb); low = kf * depth[min(r1 - H // 30, H - 1)] / max(depth[y_c], 1) * (r1 - H / 2) / (y_c - H / 2)
            if 1 < low < H * .03 and half[r1 - int(low)] > .8 * half[r1 - H // 30]: r1 -= int(round(low))   # below that is only the near rim of the bottom, seen at an angle
    if shape == "round" and not back:                                                    # a photo from slightly above shows the lid's top as an arc: the lid starts where its wall is full width
        a, b = r0 + int(H * .03), r0 + int(H * .06); full = np.where(half[r0:b] >= .99 * np.median(half[a:b]))[0]
        if len(full) and 2 < full[0] < H * .05:
            r0 += int(full[0]); front["outline"] = (r0, r1); q = max(3, H // 160); d = np.arange(q); f = 1 - .02 * (1 - np.sqrt(1 - (1 - (d + .5) / q) ** 2)); half[r0:r0 + q] *= f; depth[r0:r0 + q] *= f
    if shape == "box" and not back:                                                       # a box's sides are straight from top to bottom: a crooked last row of the photo made a ledge and a smudge under a printed box
        y = np.arange(H, dtype=float); z = slice(r0 + (r1 - r0) // 30, r1 - (r1 - r0) // 30); c = np.polyfit(y[z], half[z], 1)
        for _ in range(6): e = np.abs(np.polyval(c, y[z]) - half[z]); c = np.polyfit(y[z], half[z], 1, w=1 / (1 + (e / 1.5) ** 2))
        half[r0:r1 + 1] = np.polyval(c, y[r0:r1 + 1])
    if not back: half, mid, depth = skin.steady(half, mid, depth, r0, r1)
    V, UV, F, _ = skin.mesh(half, depth, r0, r1, n_exp, M=400 if shape == "box" else 160); faults = skin.mesh_faults(V, F)
    lit = (lambda i: i) if shape == "box" else (lambda i: skin.even_light(i, fm, half, mid))
    if back: tex = skin.bake(lit(fi), lit(bi), fm, half, mid, depth, r0, r1, n_exp, True)
    else:
        fl = fi if shape == "pouch" else lit(fi); tr = max(2, H // 90); u, v = r0 + tr, r1 - tr + 1; base = np.pad(skin.base_rows(fl[u:v], half[u:v], mid[u:v], shape in ("box", "stick")), ((u, H - v), (0, 0)), mode="edge")      # only rows that are product: the rest is background
        if shape in ("box", "stick"): base = skin.stripes(base)[1]
        front["stripes"] = len(skin.stripes(base)[0]) if shape in ("box", "stick") else 0
        if shape == "pouch": base = np.repeat(np.median(fi[fm > 0], 0)[None].astype(np.float32), H, 0)          # a pouch is one colour; its folds are the photo's light, not print
        elif shape != "stick": fl = skin.flatten(skin.align(fl, fm, base, half, mid) if shape == "round" else fl, fm, base); front["evened"] = True
        e = max(5, H // 220) | 1; k = cv2.erode(cv2.copyMakeBorder(fm, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((e, e), np.uint8))[1:-1, 1:-1] > 0; fl = np.where(k[..., None], fl, np.repeat(base[:, None], W, 1).astype(np.uint8)).astype(np.uint8)   # the photo's rim is half background
        tex = skin.bake(fl, np.repeat(base[:, None], W, 1).astype(np.uint8), fm, half, mid, depth, r0, r1, n_exp, False, plain=base, rim_at=(.992, .9995) if shape == "box" else (rim, rim + .045), ends=.002 if shape == "box" else .012, lid=lid, ringed=shape != "stick")
    vol = abs(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)   # in pixels cubed
    return V, UV, F, tex, faults, vol, how

SIZE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(fl\.?\s*oz|ml|cl|l|g)\b", re.I)
def printed_ml(lines):
    for l in lines:
        for n, u in SIZE.findall(l["text"]):
            v = float(n.replace(",", ".")); u = u.lower().replace(" ", "").replace(".", "")
            if u in ("ml", "cl", "l", "floz"): ml = v * {"ml": 1, "cl": 10, "l": 1000, "floz": 29.57}[u]; return ml if 5 <= ml <= 5000 else None
    return None

def finish(V, UV, F, scale):
    P = V * scale; P[:, 0] -= (P[:, 0].max() + P[:, 0].min()) / 2
    P = P.astype(np.float32); return skin.own_light(P, skin.normals(P, F), UV, F)

def bolder(tex, amount=.6): return cv2.addWeighted(cv2.erode(tex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))), amount, tex, 1 - amount, 0)

def render(glb, views, d):
    f = d / "views.json"; f.write_text(json.dumps(dict(w=1080, h=1920, views=views))); subprocess.run(["blender", "-b", "-P", str(HERE / "blender_shots.py"), "--", str(glb), str(f), str(d)], check=True, capture_output=True, timeout=1200)
    for v in views:                                                                      # laid on a colour no product is, and a touch of crispness lost in shrinking put back
        p = d / f"{v['name']}.png"; im = cv2.imread(str(p), -1).astype(np.float32); al = im[..., 3:] / 255; rgb = im[..., :3]; rgb = np.clip(rgb * 1.3 - cv2.GaussianBlur(rgb, (0, 0), .8) * .3, 0, 255); cv2.imwrite(str(p), (rgb * al + np.array(BG, np.float32) * (1 - al)).astype(np.uint8))

BG = [255, 0, 255]                                                                       # a colour no product is: a dark blue background hid the edges of dark green labels
def inside(im):
    d = np.abs(im.astype(int) - BG).sum(2) > 60; n, lab, st, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8)); k = 1 + int(np.argmax(st[1:, 4])); x, y, w, h, _ = st[k]
    c, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); full = np.zeros(d.shape, np.uint8); cv2.drawContours(full, c, -1, 1, -1)   # dark print isn't a hole
    return im[y:y + h, x:x + w], full[y:y + h, x:x + w] > 0

def read_crop(c, k):
    with tempfile.TemporaryDirectory() as d: cv2.imwrite(f"{d}/c.png", cv2.copyMakeBorder(cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_LANCZOS4), 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(60, 48, 40))); return text_of(read([f"{d}/c.png"])[0])

AROUND = [dict(name=f"around_{az:03d}_{el:+d}", az=az, elev=el) for az, el in [*((a, 0) for a in range(0, 360, 30)), (20, 55), (200, 55), (60, -55), (90, 85), (20, 85), (30, -85)]]
def artifacts(model, d):
    """Look from 18 angles, above and below included: background showing through, and lines or creases running down the product where the
    label has none. Print is allowed only where a photo put it, so lines are looked for on the sides, between the two photos."""
    render(model, [dict(v, dist=1.2, fill=.5) for v in AROUND], d); holes, lines, own = [], [], []
    for v in AROUND:
        im = cv2.imread(str(d / f"{v['name']}.png")); bg = np.abs(im.astype(int) - BG).max(2) <= 14; n, lab, st, _ = cv2.connectedComponentsWithStats((~bg).astype(np.uint8)); body = lab == 1 + int(np.argmax(st[1:, 4]))
        c, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); full = np.zeros(body.shape, np.uint8); cv2.drawContours(full, c, -1, 1, -1); gap = cv2.morphologyEx(((full > 0) & bg).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if gap.sum() > 12 or n > 2 and (np.sort(st[1:, 4])[-2] > 40): holes.append(v["name"])
        if v["az"] in (0, 90, 180, 270) and not v["elev"]:
            x, y, w, h = cv2.boundingRect(full); g = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]; L, R = edges(full * 255); found = []
            for a, b in ((.2, .4), (.4, .65), (.65, .88), (.92, .975)):                  # straighten bands of rows, average each down its length: only a line that runs along the product survives
                rows = range(y + int(h * a), y + int(h * b)); strip = np.array([np.interp(np.linspace(L[r] + .3 * (R[r] - L[r]), L[r] + .7 * (R[r] - L[r]), 64), np.arange(g.shape[1]), g[r]) for r in rows if R[r] - L[r] > 12])
                if len(strip) > 10: p = np.median(strip, 0); found.append(float(np.abs(p - cv2.GaussianBlur(p.reshape(1, -1), (0, 0), 6, borderType=cv2.BORDER_REPLICATE).ravel())[6:-6].max()))
            (lines if v["az"] in (90, 270) else own).append(round(max(found) if v["az"] in (90, 270) else min(found), 1))
    tiles = [cv2.resize(cv2.imread(str(d / f"{v['name']}.png"))[300:1620], (300, 367), interpolation=cv2.INTER_AREA) for v in AROUND]; cv2.imwrite(str(d / "around.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in (0, 6, 12)]), [cv2.IMWRITE_JPEG_QUALITY, 92]); limit = max(2.0, 1.25 * max(own))     # lightness steps of 0-100; about 2 is the faintest line an eye picks out. A striped product may show its own stripes, never a stronger line
    return holes, max(lines), round(limit, 1)

def geometry(model):
    """The points and faces of any .glb, for checking models made elsewhere too."""
    import struct
    b = Path(model).read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); o = 28 + n; P, F = [], []
    def acc(i):
        a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]; k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        return np.frombuffer(b, t, a["count"] * k, o + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    for m in j["meshes"]:
        for p in m["primitives"]: base = sum(map(len, P)); P.append(acc(p["attributes"]["POSITION"])); F.append(acc(p["indices"]).reshape(-1, 3).astype(np.int64) + base)
    return np.concatenate(P).astype(np.float64), np.concatenate(F)

def verify(out, front, back, faults):
    d = out / "checks"; d.mkdir(exist_ok=True); ph = lambda px: px / 1920; asp = front["aspect"]
    tall = lambda px: min(px, int(1000 / asp)) if asp > .7 else px
    v = [dict(name="front_large", dist=2.5, fill=ph(tall(1500))), dict(name="back_large", dist=2.5, az=180, fill=ph(tall(1500))), dict(name="left", dist=2.5, az=90, fill=ph(tall(1300))), dict(name="quarter", dist=.8, az=32, elev=8, fill=ph(tall(1300) * .8))]
    far = [dict(name=f"front_{px}", dist=2.5, fill=ph(tall(px))) for px in (700, 500, 350, 250)]
    render(out / "model.glb", v + far[:2], d); render(out / "model_far.glb", far[2:], d); C = []
    add = lambda what, ok, detail: C.append(dict(check=what, ok=bool(ok), detail=detail))
    holes, line, limit = artifacts(out / "model.glb", d); found, n = hunt.pictures(out / "model.glb", d / "hunt")
    add(f"Artifact hunt: no holes or gaps from {n} directions, above and below", not found, f"{len(found)} spots; see checks/hunt/found.jpg" if found else "clean")
    if front.get("bg") is not None: tx = cv2.imread(str(out / "skin.png")).astype(int); bad = int((np.abs(tx - front["bg"]).max(2) < 60).sum()); add("None of the photo's background is on the skin", bad < 5, f"{bad} pixels" if bad >= 5 else "clean")
    add("The skin is sealed: no holes, folds or flipped faces", not faults, "; ".join(faults) or "every edge is shared by exactly two faces")
    add("Nothing shows through from any of 18 angles, top and bottom included", not holes, ", ".join(holes) or "solid from every angle")
    add("No seam or crease down either side", line <= limit, f"strongest line {line} (limit {limit}: the product's own stripes, or 2 when it has none)")
    label = front.get("label_text") or "\n".join(l["text"] for l in front["lines"]); head = [l for l in front["lines"] if l["h"] >= .4 * front["big"]]; headline = front["label_text"].split("\n")[0] if front.get("label_text") else "\n".join(l["text"] for l in head)
    c, m = inside(cv2.imread(str(d / "front_large.png"))); s, miss = max((score(label, read_crop(c, k)) for k in (1, 2, 3)), key=lambda r: r[0])
    add("Every word on the front reads up close", s >= .95, f"{100 * s:.0f}% of {len(words(label))} words" + (f"; missed {' '.join(miss[:8])}" if miss else ""))
    o0, o1 = front.get("outline", (0, front["mask"].shape[0] - 1)); fm = cv2.resize(front["mask"][o0:o1 + 1], (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0; iou = (fm & m).sum() / (fm | m).sum(); add("Outline matches the photo", iou >= .97, f"{100 * iou:.1f}% the same")
    fi = cv2.resize(front["im"][o0:o1 + 1], (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA); core = cv2.erode((fm & m).astype(np.uint8), np.ones((max(3, m.shape[1] // 8),) * 2, np.uint8)) > 0
    de_note = ""
    L1, L2 = (cv2.cvtColor((cv2.GaussianBlur(i, (0, 0), 6) / 255).astype(np.float32), cv2.COLOR_BGR2LAB) for i in (c, fi)); de = float(np.median(np.linalg.norm(L1 - L2, axis=2)[core])) if core.any() else 99
    if front.get("evened") and core.any():                                               # the photo's own light was taken off on purpose: hue is compared spot by spot, brightness row by row
        M1, M2 = (np.ma.masked_array(a[..., 0], ~core) for a in (L1, L2)); dl = np.ma.median(M1, axis=1) - np.ma.median(M2, axis=1); rows = core.sum(1) > 20; dab = np.median(np.linalg.norm((L1 - L2)[..., 1:], axis=2)[core]); de = float(np.hypot(dab, np.median(np.abs(np.asarray(dl[rows]))))); de_note = ", brightness compared row by row"
    add("Colours match the photo", de <= 8, f"typical difference {de:.1f} (under about 8 looks the same in a scene{de_note})")
    for q in crisp.verdict(cv2.imread(str(out / "skin.png")), c, fi, (fm & m).astype(np.uint8)): add(*q)
    if "stripes" in front: add("No band of print colour runs round the plain sides", front["stripes"] < 12, f"{front['stripes']} rows of another colour")
    sm = getattr(skin.bake, "smudges", []); add("Sharpening changed no more than edges: no smudges or lost print", not sm, f"{len(sm)} spots at {sm[:3]}" if sm else "clean")
    far_scores = {}
    for px in (700, 500, 350, 250):
        c2, _ = inside(cv2.imread(str(d / f"front_{px}.png"))); texts = [read_crop(c2, k) for k in (2, 3, 4)]; far_scores[px] = dict(all=round(max(score(label, t)[0] for t in texts), 2), name=round(max(score(headline, t)[0] for t in texts), 2), px=int(c2.shape[0]))
    add("The name reads from a distance (350 px tall, about a fifth of the frame)", far_scores[350]["name"] >= .75, f"{100 * far_scores[350]['name']:.0f}% of the name words; all print {100 * far_scores[350]['all']:.0f}%")
    add("Body print reads at 700 px tall", far_scores[700]["all"] >= .8, f"{100 * far_scores[700]['all']:.0f}%")
    if back:
        c3, _ = inside(cv2.imread(str(d / "back_large.png"))); bl = "\n".join(l["text"] for l in back["lines"]); sb, mb = score(bl, read_crop(c3, 2)); add("The back reads up close", sb >= .9, f"{100 * sb:.0f}% of {len(words(bl))} words" + (f"; missed {' '.join(mb[:8])}" if mb else ""))
    ims = [inside(cv2.imread(str(d / f"{n}.png")))[0] for n in ("front_large", "quarter", "left", "back_large")] + [inside(cv2.imread(str(d / f"front_{p}.png")))[0] for p in (500, 350, 250)]
    hh = 900; tiles = [cv2.resize(front["im"], (int(hh * asp), hh), interpolation=cv2.INTER_AREA)] + [cv2.resize(i, (int(i.shape[1] * hh / i.shape[0]), hh), interpolation=cv2.INTER_AREA if i.shape[0] > hh else cv2.INTER_CUBIC) for i in ims[:4]]
    small = [cv2.copyMakeBorder(i, hh - min(hh, i.shape[0]), 0, 20, 20, cv2.BORDER_CONSTANT, value=(64, 48, 32)) if i.shape[0] < hh else cv2.resize(i, (int(i.shape[1] * hh / i.shape[0]), hh)) for i in ims[4:]]
    cv2.imwrite(str(d / "sheet.jpg"), np.hstack([cv2.copyMakeBorder(t[-hh:], 0, 0, 12, 12, cv2.BORDER_CONSTANT, value=(64, 48, 32)) for t in tiles + small]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return C, far_scores

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--shape", default="auto", choices=["auto", "round", "tube", "box", "pouch", "stick"]); ap.add_argument("--height-cm", type=float); ap.add_argument("--front"); ap.add_argument("--back"); ap.add_argument("--depth-ratio", type=float); ap.add_argument("--depth-how"); ap.add_argument("--size-how"); ap.add_argument("--no-level", action="store_true"); ap.add_argument("--rim", type=float, default=.94); ap.add_argument("--label-text"); ap.add_argument("--lid", type=float, default=0.0); a = ap.parse_args()      # depth as a share of the width, when measured from an angled photo
    src, out = Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=True); work = out / "work"; work.mkdir(exist_ok=True)
    say = lambda stage, **k: (out / "status.json").write_text(json.dumps(dict(stage=stage, **k)))
    try:
        ensure_cut(); say("looking at the pictures"); files = sorted(f for f in src.iterdir() if f.suffix.lower() in VIDEO | IMAGE); pics = []
        use = [f for f in files if f.suffix.lower() in IMAGE] + [x for f in files if f.suffix.lower() in VIDEO for x in frames_of(f, work)]
        if not use: raise SystemExit("no pictures or video to work from")
        for i, f in enumerate(use): say("cutting out and reading", at=i + 1, of=len(use)); p = study(f, work); pics += [p] if p else []
        if not pics: raise SystemExit("couldn't find a product in these pictures")
        say("choosing the front and back"); front, back, side = choose(pics, a.front, a.back)
        if not front["lines"]: raise SystemExit("the front has no readable text; add a sharper, straight-on picture of the label")
        front["label_text"] = a.label_text                                                # the print as a person reads it on the photo, when the reader slips on it
        shape, why = guess_shape(front["im"], front["mask"]) if a.shape == "auto" else (a.shape, "chosen by hand")
        say("building the 3D shape"); V, UV, F, tex, faults, vol, depth_how = build(front, back, side, shape, a.depth_ratio, a.depth_how, a.no_level, a.rim, a.lid); fi, fm = front["im"], front["mask"]; H = fm.shape[0]
        ml = printed_ml(front["lines"] + (back["lines"] if back else []))
        if a.height_cm: h_cm, size_how = a.height_cm, a.size_how or "given"
        elif ml: h_cm, size_how = round(H * (ml * 1.08 / vol) ** (1 / 3), 1), f"estimated from the printed {ml:g} mL; measure it to be exact"
        else: h_cm, size_how = 15.0, "unknown, placeholder; enter the real height"
        cv2.imwrite(str(out / "skin.png"), tex); rim = cv2.imread(front["file"])[:3].reshape(-1, 3); bgc = np.median(rim, 0); front["bg"] = bgc if (np.abs(rim - bgc).max(1) < 10).mean() > .9 and np.ptp(bgc) > 120 else None      # only a colour the product can't have
        P, N, UV, F = finish(V, UV, F, h_cm / 100 / H); ro = .85 if shape in ("pouch", "box", "stick") and not back else .55; write_glb(out / "model.glb", P, N, UV, F, tex, wrap=True, rough=ro); write_glb(out / "model_far.glb", P, N, UV, F, bolder(tex), wrap=True, rough=ro); cv2.imwrite(str(out / "label_front.png"), np.dstack([fi, fm]))
        say("checking it against the photo"); checks, far = verify(out, front, back, faults)
        brand = front["label_text"].split("\n")[0] if front.get("label_text") else max(front["lines"], key=lambda l: l["h"])["text"]
        unseen = [] if back else ["back"]; unseen += [] if side is not None or shape in ("round", "tube") else ["sides and depth"]
        sha = lambda f: hashlib.sha256((out / f).read_bytes()).hexdigest()
        d = dict(ok=all(c["ok"] for c in checks), model_sha256=sha("model.glb"), far_sha256=sha("model_far.glb"), brand_guess=re.sub(r"[®™©]", "", brand).strip(), shape=shape, shape_why=why, depth=depth_how, height_cm=h_cm, size_how=size_how, width_cm=round(float(np.ptp(P[:, 0]) * 100), 2), depth_cm=round(float(np.ptp(P[:, 2]) * 100), 2), printed_ml=ml,
                 front=dict(file=front["file"], px=list(fm.shape[::-1]), cut=front["how"], text=[l["text"] for l in front["lines"]]), back=dict(file=back["file"], text=[l["text"] for l in back["lines"]]) if back else None, side=side["file"] if side else None, unseen=unseen,
                 label_px_per_cm=round(H / h_cm, 1), checks=checks, readable_at=far, pictures=[dict(file=p["file"], words=len(p["words"]), cut=p["how"], used=p is front and "front" or p is back and "back" or p is side and "side" or None) for p in pics], method="outline + real photo label; Vision OCR and cut-out on this Mac; no AI-made pixels")
        (out / "twin.json").write_text(json.dumps(d, indent=1)); say("done", ok=d["ok"]); print(json.dumps(dict(ok=d["ok"], shape=shape, why=why, depth=depth_how, height_cm=h_cm, size_how=size_how, front=Path(front["file"]).name, back=back and Path(back["file"]).name, side=side and Path(side["file"]).name, unseen=unseen, checks=checks, far=far), indent=1))
    except SystemExit as e: say("failed", error=str(e)); raise
    except subprocess.CalledProcessError as e: say("failed", error=((e.stderr or b"") if isinstance(e.stderr, str) else (e.stderr or b"").decode("utf8", "replace"))[-300:] or str(e)); raise
    except Exception as e: say("failed", error=f"{type(e).__name__}: {e}"); raise

if __name__ == "__main__": main()
