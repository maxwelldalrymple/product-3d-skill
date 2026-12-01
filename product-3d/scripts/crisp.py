"""Crisp print . A label photo enlarged onto a model keeps the photo's soft edges, so small print looks blurry however
many pixels it is given. Here every print edge is drawn again as one clean step, exactly where the photo has it (the half-way line between ink and label), and an ink is one even colour. Nothing is invented:
no font is guessed and no AI draws letters. `edge_width`, `wobble` and `ink_spread` measure the result; twin.py and contents_check.py refuse a model that fails."""
import cv2, numpy as np

lab = lambda a: cv2.cvtColor((np.clip(a, 0, 255) / 255).astype(np.float32), cv2.COLOR_BGR2LAB)
ss = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)

def edges_of(im, contrast=30, reach=7):
    """Where print meets label: the steepest points of strong edges, and how many pixels each takes to cross (step height over its steepest slope)."""
    L = cv2.GaussianBlur(lab(im)[..., 0], (0, 0), .5); gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8; g = np.hypot(gx, gy); rise = cv2.dilate(L, disc(reach)) - cv2.erode(L, disc(reach)); at = (rise > contrast) & (g >= .98 * cv2.dilate(g, disc(reach))) & (g > contrast / (3 * reach)); edge = reach + 1; at[:edge], at[-edge:], at[:, :edge], at[:, -edge:] = False, False, False, False
    return at, rise / np.maximum(g, 1e-3)

def edge_width(im, mask=None, contrast=30, reach=7):
    """(middle, worst tenth) of how many pixels the print's edges take to go from label to ink. About 2 is a clean edge in a picture."""
    at, w = edges_of(im, contrast, reach); at = at if mask is None else at & (mask > 0)
    return (float(np.median(w[at])), float(np.percentile(w[at], 90))) if at.sum() > 80 else (0.0, 0.0)

def print_mask(im):
    """Where the print is: spots far from the label's colour around them."""
    H, W = im.shape[:2]; s = max(1, H // 500); k = max(9, int(H * .16 / s)) | 1; sm = cv2.resize(im, (W // s, H // s), interpolation=cv2.INTER_AREA); B = cv2.resize(cv2.medianBlur(sm, min(k, 255)), (W, H), interpolation=cv2.INTER_LINEAR); d = np.linalg.norm(lab(im) - lab(B), axis=2); return d

def wobble(im, mask):
    """How rough the outlines of the big letters are, in pixels: how far they stray from themselves smoothed along their length. Corners are few, so the middle value ignores them."""
    e = max(7, mask.shape[1] // 40) | 1; mask = cv2.erode(cv2.copyMakeBorder((mask > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((e, e), np.uint8))[1:-1, 1:-1]      # the product's own edge is not print: counting it made every box look smooth
    d = print_mask(im) * (mask > 0); top = np.percentile(d[mask > 0], 99.5); c, _ = cv2.findContours((d > top / 2).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); out, wt = [], []; smooth = cv2.GaussianBlur(d, (0, 0), .7)
    for q in c:
        p = q[:, 0].astype(np.float32)
        if len(p) < 200: continue
        gx, gy = (cv2.Sobel(smooth, cv2.CV_32F, *o, ksize=3)[p[:, 1].astype(int), p[:, 0].astype(int)] / 8 for o in ((1, 0), (0, 1))); g2 = gx * gx + gy * gy + 1e-3; off = (top / 2 - smooth[p[:, 1].astype(int), p[:, 0].astype(int)]) / g2; p = p + np.stack([np.clip(gx * off, -1.5, 1.5), np.clip(gy * off, -1.5, 1.5)], 1)                       # to a fraction of a pixel
        n = 24; w = np.hanning(2 * n + 1); w /= w.sum(); P = np.vstack([p[-n:], p, p[:n]]); s = np.stack([np.convolve(P[:, i], w, "valid") for i in (0, 1)], 1); out.append(np.linalg.norm(p - s, axis=1)); wt.append(len(p))
    return float(np.median(np.concatenate(out))) if out else 0.0

def ink_spread(skin):
    """How uneven white ink is on the skin, in lightness steps of 0-100 (between its 10th and 90th percentile). Print of other colours is not judged."""
    d = print_mask(skin); l = lab(skin); ink = (d > 34) & (l[..., 0] > 66) & (np.hypot(l[..., 1], l[..., 2]) < 14); e = cv2.erode(ink.astype(np.uint8), disc(3)) > 0
    return float(np.ptp(np.percentile(l[..., 0][e], (10, 90)))) if e.sum() > 2000 else 0.0

def all_round(skin):
    """Rows to leave out of the print check: a lid's gap or a label's border runs all the way round and is not print."""
    L = np.median(lab(skin[:, ::8])[..., 0], 1); r = max(6, len(L) // 200); p = np.pad(L, r, mode="edge"); w = np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1); return cv2.dilate((np.ptp(w, axis=1) > 5).astype(np.uint8).reshape(-1, 1), np.ones((4 * r + 1, 1), np.uint8)).ravel() > 0

def smudges(before, after):
    """Spots where sharpening changed the label itself, not just its edges: smudges, smears, lost print. Both skins are seen a little out of focus; white ink may only get whiter. Returns [(x, y, points)]."""
    soft = float(np.clip(edge_width(before, reach=12)[0], 3, 14)); f = lambda v: lab(cv2.GaussianBlur(v.astype(np.float32), (0, 0), soft * 1.6)); p, q = f(before), f(after); d = np.abs(q - p); white = (cv2.dilate(lab(before)[..., 0], disc(soft * 1.5)) > 70) & (q[..., 0] > p[..., 0]) & (np.hypot(q[..., 1], q[..., 2]) < np.hypot(p[..., 1], p[..., 2]) + 4) & (cv2.dilate(lab(after)[..., 0], disc(soft * 3)) > 80); bad = ((np.hypot(d[..., 1], d[..., 2]) > 18) & ~white) | ((d[..., 0] > 17) & ~white); n, l, st, c = cv2.connectedComponentsWithStats(bad.astype(np.uint8)); return [(int(c[k][0]), int(c[k][1]), int(st[k, 4])) for k in range(1, n) if st[k, 4] > 600]

def verdict(skin, render, photo, mask):
    """The print checks: [(what, ok, detail)]. skin = the model's texture, render = it seen from the front, photo = the front photo at the same size, mask = the product in both."""
    keep = np.repeat((~all_round(skin)).astype(np.uint8)[:, None], skin.shape[1], 1); mid, worst = edge_width(skin, keep, reach=12); a, b = wobble(render, mask), wobble(photo, mask); sp = ink_spread(skin)
    return [("Print edges are sharp close up", mid <= 2.8 and worst <= 3.9, f"an edge takes {mid:.1f} points of the skin, the worst tenth {worst:.1f} (at most 2.8 and 3.9)"),
            ("Letter outlines are smooth, not wobbly", a <= max(b * 1.3, b + .06), f"{a:.2f} px rough, the photo's own letters {b:.2f}"),
            ("White ink is one white", sp <= 8, f"varies {sp:.1f} of 100 (at most 8)")]

def wmean(T, w, s):
    """Blurred average of T counting only where w says so (worked at a size that suits the blur)."""
    k = max(1, int(s / 4)); h, v = T.shape[:2]; a, b = cv2.resize(T * w[..., None], (max(1, v // k), max(1, h // k)), interpolation=cv2.INTER_AREA), cv2.resize(w, (max(1, v // k), max(1, h // k)), interpolation=cv2.INTER_AREA); a, b = cv2.GaussianBlur(a, (0, 0), s / k), cv2.GaussianBlur(b, (0, 0), s / k); q = a / np.maximum(b, 1e-7)[..., None]; return cv2.resize(q, (v, h), interpolation=cv2.INTER_LINEAR), cv2.resize(b, (v, h), interpolation=cv2.INTER_LINEAR)

def sharpen(tex, soft=None, even=True, body=None):
    """Every print edge becomes a clean step. The label colour under the print (B) and the ink's own colour (C) are found, then how much ink covers each spot (a): the true edge is where half is covered, so thin
    strokes keep their place and weight, and the photo's halos go. `soft` is how many pixels an edge takes now (measured when not given); `body` the label's own
    colour, row by row, when it is known."""
    soft = soft or edge_width(tex, reach=12)[0]
    if soft < 1.6: return tex
    soft = float(np.clip(soft, 3.0, 14)); T = tex.astype(np.float32); H, W = T.shape[:2]; f = 8; small = cv2.resize(tex, (W // f, H // f), interpolation=cv2.INTER_AREA); k = max(15, int(H * .11 / f)) | 1; B = cv2.resize(cv2.GaussianBlur(cv2.medianBlur(cv2.copyMakeBorder(small, k, k, k, k, cv2.BORDER_REPLICATE), k)[k:-k, k:-k], (0, 0), 1.5), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if body is not None: B = np.repeat(cv2.resize(body.astype(np.float32).reshape(-1, 1, 3), (1, H), interpolation=cv2.INTER_LINEAR), W, 1)
    d = np.linalg.norm(lab(T) - lab(B), axis=2); peak = cv2.dilate(d, disc(soft * 2)); w = (d / 100) ** 4 * ss(.75, .97, d / np.maximum(peak, 1)) * ss(22, 34, d) + 1e-9; C, n = wmean(T, w, soft * 5); axis = C - B; a = ((T - B) * axis).sum(2) / np.maximum((axis ** 2).sum(2), 1); a = cv2.GaussianBlur(np.clip(a, 0, 1.0), (0, 0), soft * .18)
    # print has a steep outline all round; a fold's sheen is soft and is left alone
    ink = ((a > .5) & (peak > 30)).astype(np.uint8); g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)) / 8; rim = ink - cv2.erode(ink, np.ones((3, 3), np.uint8)); cnt, lb, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8); r = rim > 0; tot = np.bincount(lb[r], minlength=cnt); hard = np.bincount(lb[r & (g > .22 / soft)], minlength=cnt); keep = (hard > .6 * np.maximum(tot, 1)) & (st[:, 4] > soft * 2) & (st[:, 2] < .55 * W); keep[0] = False
    core = lb * (cv2.erode(ink, disc(1)) > 0); area = np.bincount(core.ravel(), minlength=cnt).astype(float); area[0] = 0; LT, LB = lab(T), lab(B); mean = np.stack([np.bincount(core.ravel(), weights=LT[..., i].ravel(), minlength=cnt) for i in range(3)], 1) / np.maximum(area, 1)[:, None]; on = np.bincount(core.ravel(), weights=LB[..., 0].ravel(), minlength=cnt) / np.maximum(area, 1) > 60
    for side in (True, False):                                                            # each label panel has its ink; a sticker, seal or hologram of another colour is left as the photo has it
        k = np.where(keep & (on == side) & (area > 0))[0]
        if len(k): o = k[np.argsort(mean[k, 0])]; main = np.stack([mean[k][np.argsort(mean[k, i]), i][np.searchsorted(np.cumsum(area[k][np.argsort(mean[k, i])]), area[k].sum() / 2)] for i in range(3)]); keep[k[np.linalg.norm(mean[k] - main, axis=1) > 30]] = False
    ink = keep[lb].astype(np.uint8)
    near = cv2.dilate(ink, disc(soft * 1.5)); m = cv2.GaussianBlur(near.astype(np.float32), (0, 0), soft * .4)[..., None]; clear = 1 - cv2.dilate(ink, disc(soft * 1.1)).astype(np.float32); under, n2 = wmean(T, clear + 1e-6, soft * 1.6); t = ss(.01, .06, n2)[..., None]; far, _ = wmean(T, clear + 1e-6, soft * 8); under = under * t + far * (1 - t)
    if even:                                                                              # white ink is one white everywhere: the photo's light on it was taken off with the label's, which left it grey in places
        l = lab(C); white = (l[..., 0] > 66) & (np.hypot(l[..., 1], l[..., 2]) < 14); q = (ink > 0) & white
        if q.sum() > 500: top = np.minimum(np.median(T[q & (l[..., 0] >= np.percentile(l[..., 0][q], 80))], 0), 250); C = np.where(white[..., None], top, C)
    s = np.clip(.5 + (a - .47) * max(1.2, soft / 1.7), 0, 1)[..., None] * m; base = T * (1 - m) + under * m; out = base * (1 - s) + C * s
    if body is not None:                                                                  # a label's own border or a lid's gap runs all the way round: left as it is, or it breaks into dashes
        q = lab(body.astype(np.float32).reshape(-1, 1, 3))[..., 0].ravel(); q = np.interp(np.linspace(0, len(q) - 1, H), np.arange(len(q)), q); r_ = max(4, H // 400); w_ = np.lib.stride_tricks.sliding_window_view(np.pad(q, r_, mode="edge"), 2 * r_ + 1); line = cv2.dilate((np.ptp(w_, axis=1) > 8).astype(np.uint8).reshape(-1, 1), np.ones((2 * r_ + 1, 1), np.uint8)).astype(np.float32); line = cv2.GaussianBlur(line, (1, 2 * r_ + 1), r_ / 2)[..., None]; out = out * (1 - line) + T * line
    # only edges may change: seen a little out of focus the label must look as it did, or that spot goes back to the photo (a pouch grew smudges beside its A)
    f = lambda v: lab(cv2.GaussianBlur(v.astype(np.float32), (0, 0), soft * 1.6)); p, q = f(T), f(out); df = np.abs(q - p); wrong = (np.hypot(df[..., 1], df[..., 2]) > 14) | ((df[..., 0] > 13) & ~((cv2.dilate(ink, disc(soft * 2)) > 0) & (q[..., 0] > p[..., 0]) & (np.hypot(lab(C)[..., 1], lab(C)[..., 2]) < 14))); bad = cv2.GaussianBlur(cv2.dilate(wrong.astype(np.uint8), disc(soft * 2)).astype(np.float32), (0, 0), soft)[..., None]; out = out * (1 - bad) + T * bad
    return np.clip(out, 0, 255).astype(np.uint8)
