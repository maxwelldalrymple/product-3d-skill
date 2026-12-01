"""One sealed skin for a product: a closed shape with shared corners (no seam, no hole) and a label baked all the way round it.
The front and back photos are laid on where they really face the camera; where a side turns away (and a photo only has a squashed,
shaded sliver of it) the product's own body colour carries on smoothly from front to back. Baked-in shading is evened out so the
renderer's light is the only light."""
import cv2, numpy as np, crisp

def edges(m):
    W = m.shape[1]; L = np.array([np.argmax(r > 0) if r.any() else W // 2 for r in m]); R = np.array([W - 1 - np.argmax(r[::-1] > 0) if r.any() else W // 2 for r in m]); return L, R

def outline(m):
    """Half-width and middle of every row, sub-pixel and smooth. A tight crop leaves a ragged first row: rounded ends are finished as a
    clean curve fitted to the rows just inside."""
    H = len(m); s = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2, borderType=cv2.BORDER_REPLICATE); W = m.shape[1]
    half = np.zeros(H); mid = np.zeros(H)
    for y in range(H):
        on = np.where(s[y] >= .5)[0]
        if len(on) < 2: half[y] = 0; mid[y] = W / 2; continue
        a, b = on[0], on[-1]
        l = a - (s[y, a] - .5) / max(1e-3, s[y, a] - (s[y, a - 1] if a else 0)) if a else -.5
        r = b + (s[y, b] - .5) / max(1e-3, s[y, b] - (s[y, b + 1] if b < W - 1 else 0)) if b < W - 1 else W - .5
        half[y] = (r - l) / 2; mid[y] = (r + l) / 2
    rows = np.where(half > 1)[0]; r0, r1 = rows[0], rows[-1]; n = max(8, H // 70)
    for end, step in ((r0, 1), (r1, -1)):
        near, far = end + step * np.arange(n // 2, 3 * n), end + step * np.arange(0, n // 2)
        if 0 <= near.min() and near.max() < H and half[near[0]] < .93 * half[near[-1]]:           # a rounded end: half² is close to a smooth curve in y
            d = np.abs(near - end).astype(float); k = np.polyfit(d, half[near] ** 2, 2); v = np.polyval(k, np.abs(far - end)); half[far] = np.sqrt(np.maximum(v, 4)); mid[far] = np.median(mid[near])
            zone = slice(end, end + 2 * n) if step > 0 else slice(end - 2 * n + 1, end + 1); half[zone] = np.sqrt(np.maximum(4, cv2.GaussianBlur((half[zone] ** 2).reshape(-1, 1), (1, 9), 0, borderType=cv2.BORDER_REFLECT_101).ravel()))
    w = max(5, H // 60) | 1; body = np.arange(r0 + 2 * n, r1 - 2 * n)                                 # a cut-out's edge wobbles by a pixel; where a side turns away that wobble frays print, so the long sides are smoothed
    for a in (half, mid):
        s1 = cv2.GaussianBlur(a[r0:r1 + 1].reshape(-1, 1), (1, 5), 0, borderType=cv2.BORDER_REPLICATE).ravel(); s2 = cv2.GaussianBlur(a[r0:r1 + 1].reshape(-1, 1), (1, w), 0, borderType=cv2.BORDER_REPLICATE).ravel(); a[r0:r1 + 1] = s1
        calm = np.abs(s2 - s1)[body - r0] < max(1.2, H / 900); a[body] = np.where(calm, s2[body - r0], s1[body - r0])   # never across a real step such as a cap
    return half, mid, r0, r1

def tube_depth(half, cap, r0, r1, wide_top, seal):
    """Round at the cap, a straight wedge to the crimp, then a flat crimped strip of even thickness."""
    y = np.arange(len(half), dtype=float); end = r0 if wide_top else r1; cap = float(cap); ac = half[int(np.clip(cap, r0, r1))]; crimp = end + (cap - end) * .045
    t = np.clip((cap - y) / (cap - crimp), 0, 1); s = seal + (ac - seal) * (1 - t)
    s += (ac - seal) * .06 * np.sin(np.pi * t)                                                       # filled tubes bulge a little
    lim = (y >= cap) if wide_top else (y <= cap); d = np.where(lim, half, np.minimum(s, half)); k = max(3, len(half) // 45) * 2 + 1
    sm = cv2.GaussianBlur(d.reshape(-1, 1), (1, k), 0, borderType=cv2.BORDER_REPLICATE).ravel(); return np.where(lim, d, sm)

def section(h, d, n, M, dense=1440):
    """M points round one row, evenly spaced along the surface, and how squarely each faces front (+1) or back (-1)."""
    th = np.linspace(0, 2 * np.pi, dense + 1) + np.pi; c, s = (np.where(np.abs(v) < 1e-9, 0, v) for v in (np.cos(th), np.sin(th)))   # exact zeros, or square corners leave a hairline gap where the wrap closes
    x = h * np.sign(c) * np.abs(c) ** (2 / n); z = -d * np.sign(s) * np.abs(s) ** (2 / n)   # from the left side, over the front, to the back
    L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))]); at = np.linspace(0, L[-1], M + 1)
    X, Z = np.interp(at, L, x), np.interp(at, L, z); X[-1], Z[-1] = X[0], Z[0]; nx = np.sign(X) * (np.abs(X) / max(h, 1e-6)) ** (n - 1) / max(h, 1e-6); nz = np.sign(Z) * (np.abs(Z) / max(d, 1e-6)) ** (n - 1) / max(d, 1e-6)
    return X, Z, nz / (np.hypot(nx, nz) + 1e-12)

def mesh_rows(H, r0, r1, N=260): e = np.arange(max(8, H // 25)); ys = np.unique(np.concatenate([np.linspace(r0, r1, N).round().astype(int), r0 + e, r1 - e])); return ys[(ys >= r0) & (ys <= r1)]

def steady(half, mid, depth, r0, r1):
    """Print is laid on row by row; if the rows' widths or middles jitter with the cut-out's ragged edge, every letter wobbles (a pouch). The label gets exactly the widths the model's own rows have, and a middle that only bends slowly."""
    H = len(half); ys = mesh_rows(H, r0, r1); y = np.arange(H); t = (y - r0) / max(1, r1 - r0) * 2 - 1; ok = np.zeros(H, bool); ok[r0:r1 + 1] = True; w = ok.astype(float); A = np.stack([t ** 0, t, t * t], 1)
    for _ in range(8): c = np.linalg.lstsq(A * w[:, None] ** .5, mid * w ** .5, rcond=None)[0]; w = ok / (1 + ((A @ c - mid) / 2) ** 2)
    return np.where(ok, np.interp(y, ys, half[ys]), half), A @ c, np.where(ok, np.interp(y, ys, depth[ys]), depth)

def mesh(half, depth, r0, r1, n, N=260, M=160):
    H = len(half); ys = mesh_rows(H, r0, r1, N); V, UV = [], []
    for y in ys:
        X, Z, _ = section(half[y], depth[y], n, M)
        for j in range(M + 1): V.append((X[j], H - y, Z[j])); UV.append((j / M, (y + .5) / H))
    F = []; K = M + 1
    for i in range(len(ys) - 1):
        for j in range(M): p = i * K + j; q = p + K; F += [(p, q, p + 1), (p + 1, q, q + 1)]
    for i, flip in ((0, True), (len(ys) - 1, False)):                                                 # both ends closed, sharing their ring's positions
        y = ys[i]; c = len(V); V.append((0, H - y, 0)); UV.append((.25, (np.clip(y + H * (.02 if flip else -.025), r0, r1) + .5) / H)); b = len(V)   # the end takes the colour just inside it
        for j in range(M + 1): V.append(V[i * K + j]); UV.append(UV[c])
        for j in range(M): t = (c, b + j, b + j + 1); F.append(t if flip else t[::-1])
    return np.array(V, np.float64), np.array(UV, np.float32), np.array(F, np.uint32), ys

def normals(P, F):
    """Smooth normals with every copy of the same point sharing one normal (so the wrap line can't show), flat on the two end caps."""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); n = np.zeros_like(P); cap = np.abs(fn[:, 1]) > .999 * (np.linalg.norm(fn, axis=1) + 1e-20); cid = np.zeros(len(P), int); cid[np.unique(F[cap])] = 1
    key = np.round(P / (np.ptp(P, 0).max() * 1e-6)).astype(np.int64); _, idx = np.unique(np.c_[key, cid], axis=0, return_inverse=True); idx = idx.ravel(); acc = np.zeros((idx.max() + 1, 3))
    for c in range(3): np.add.at(acc, idx[F[:, c]], fn)
    n = acc[idx]; return (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)).astype(np.float32)

def own_light(P, N, UV, F, limit=.5):
    """Where a corner is so sharp that its smoothed lighting is over 60 degrees off a face's own direction, that face gets its own corners lit its own way (softened only with neighbours it nearly agrees with).
    Without it knife edges and box floors show black slits."""
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]).astype(np.float64); ar = np.linalg.norm(fn, axis=1); u = fn / (ar[:, None] + 1e-20); bad = np.where(((N[F] * u[:, None]).sum(2).min(1) < limit + .06) & (ar > 0))[0]
    if not len(bad): return P, N, UV, F
    _, idx = np.unique(np.round(P / (np.ptp(P, 0).max() * 1e-6)).astype(np.int64), axis=0, return_inverse=True); idx = idx.ravel(); C = idx[F]; order = np.argsort(C.ravel(), kind="stable"); srt = C.ravel()[order]; F = F.copy(); nP, nN, nU, k = [], [], [], len(P)
    for f in bad:
        for c in range(3):
            a, b = np.searchsorted(srt, C[f, c]), np.searchsorted(srt, C[f, c], side="right"); g = np.unique(order[a:b] // 3); g = g[(u[g] @ u[f]) > .8]; n = fn[g].sum(0) if len(g) else fn[f]; n = n / (np.linalg.norm(n) + 1e-20); v = F[f, c]; nP.append(P[v]); nN.append(n); nU.append(UV[v]); F[f, c] = k; k += 1
    return np.vstack([P, np.array(nP, P.dtype)]), np.vstack([N, np.array(nN, N.dtype)]), np.vstack([UV, np.array(nU, UV.dtype)]), F

def even_light(im, m, half, mid):
    """Take the photo's own shading off (dark rims, shine streaks) without touching print or real colour changes."""
    H, W = m.shape; nt = 128; t = np.linspace(-.985, .985, nt); X = (mid[:, None] + t[None] * half[:, None]).astype(np.float32); Y = np.repeat(np.arange(H, dtype=np.float32)[:, None], nt, 1)
    flat = cv2.remap(im, X, Y, cv2.INTER_AREA if W < nt else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); small = cv2.resize(flat, (nt, max(64, H // 6)), interpolation=cv2.INTER_AREA)
    w = 21; pad = np.pad(small, ((w, w), (0, 0), (0, 0)), mode="edge")                    # shading runs down the product: a long up-and-down median keeps it and drops print
    base = np.percentile(np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1, axis=0), 60, axis=-1).astype(np.uint8); base = np.where(np.abs(base.astype(int) - cv2.medianBlur(base, 9)) > 24, cv2.medianBlur(base, 9), base).astype(np.uint8)
    keep = np.clip((np.abs(t) - .78) / .12, 0, 1)[None, :, None]; base = np.clip(base * keep + cv2.GaussianBlur(base.astype(np.float32), (0, 0), sigmaX=6, sigmaY=.5, borderType=cv2.BORDER_REPLICATE) * (1 - keep), 0, 255).astype(np.uint8)   # a striped label keeps its stripes: only broad shading is evened, except right at the rims
    lab = cv2.cvtColor(base.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); ref = np.median(lab[:, nt // 4:-nt // 4], axis=1, keepdims=True)
    same = np.clip(1 - (np.linalg.norm((lab - ref)[..., 1:], axis=2) - 8) / 8, 0, 1); gain = np.clip((ref[..., 0] + 2) / (lab[..., 0] + 2), .82, 1.75); gain = 1 + (gain - 1) * same
    gain = cv2.resize(cv2.GaussianBlur(gain.astype(np.float32), (0, 0), sigmaX=.8, sigmaY=6, borderType=cv2.BORDER_REPLICATE), (nt, H), interpolation=cv2.INTER_LINEAR)
    xs = np.arange(W, dtype=np.float32)[None]; T = (xs - mid[:, None]) / np.maximum(half[:, None], 1); g = cv2.remap(gain, np.clip((T / .985 + 1) / 2 * (nt - 1), 0, nt - 1).astype(np.float32), np.repeat(np.arange(H, dtype=np.float32)[:, None], W, 1), cv2.INTER_LINEAR)
    lin = (im.astype(np.float32) / 255) ** 2.2 * g[..., None] ** 2.2; return (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)

def grow(im, m, left, right):
    """Carry the product's own body colour outward (never print), so no background can bleed into the skin."""
    e = max(5, len(m) // 170) | 1; inner = cv2.erode(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), np.ones((e, e), np.uint8))[1:-1, 1:-1]   # the photo's rim is half background
    out = im.copy(); L, R = edges(inner); W = m.shape[1]
    ok = np.where(inner.max(1) > 0)[0]
    for y in range(len(m)):
        yy = int(np.clip(y, ok[0], ok[-1])); out[y] = im[yy]; a, b = L[yy], R[yy]
        if b > a: out[y, :a] = left[yy]; out[y, b + 1:] = right[yy]
    return out

def body_colour(im, half, mid):
    """Per row, the plain colour near the left and right edges, ignoring print: what the sides are made of."""
    H, W = im.shape[:2]; out = []
    for sgn in (-1, 1):
        t = sgn * np.linspace(.55, .95, 48); X = (mid[:, None] + t[None] * half[:, None]).astype(np.float32); s = cv2.remap(im, X, np.repeat(np.arange(H, dtype=np.float32)[:, None], 48, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        lum = s.mean(2); k = np.argsort(lum, 1)[:, 24:44]; row = np.take_along_axis(s, k[..., None], 1).mean(1)
        w = max(9, H // 9) | 1; pad = np.pad(row, ((w // 2, w // 2), (0, 0)), mode="edge")             # a long median ignores printed bars but keeps a real change such as body to cap
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, w, axis=0), axis=-1); out.append(cv2.GaussianBlur(med.astype(np.float32).reshape(H, 1, 3), (1, 5), .7, borderType=cv2.BORDER_REPLICATE)[:, 0])
    return out

def rings(im, half, mid):
    """Lines that run right round (a lid seam, a ridge): the darker or lighter step each row makes against its neighbours, kept only
    where both edges of the photo agree (the middle may hold a thumb notch). Returned per row, so the sides can carry them on."""
    H, W = im.shape[:2]; parts = []; w = max(9, H // 40) | 1
    for lo, hi in ((-.93, -.76), (-.82, -.6), (.6, .82), (.76, .93)):
        t = np.linspace(lo, hi, 32); X = (mid[:, None] + t[None] * half[:, None]).astype(np.float32); s = np.median(cv2.remap(im, X, np.repeat(np.arange(H, dtype=np.float32)[:, None], 32, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32).mean(2), 1)
        pad = np.pad(s, w // 2, mode="edge"); parts.append(s - np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=-1))
    p = np.array(parts); same = (np.sign(p) == np.sign(p[:1])).all(0); return np.where(same, np.sign(p[0]) * np.abs(p).min(0), 0)

def sag(im, half, mid, y0):
    """How far a photo bends the level line at row y0 (a round cap's edge looks like a smile unless the camera is level with it): pixels the
    middle sits below the edges. 0 when there's no clear line, or it isn't that kind of curve."""
    H, W = im.shape[:2]; t = np.concatenate([np.linspace(-.92, -.1, 30), np.linspace(.1, .92, 30)]); w = max(6, H // 40); Y = np.arange(y0 - w, y0 + w + 1); Y = Y[(Y >= 0) & (Y < H)]
    X = (mid[Y][:, None] + t[None] * half[Y][:, None]).astype(np.float32); lab = cv2.cvtColor(cv2.remap(im, X, np.repeat(Y.astype(np.float32)[:, None], len(t), 1), cv2.INTER_LINEAR), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (1, 0 or 5), 1.2); g = np.linalg.norm(lab[4:] - lab[:-4], axis=2); at = Y[2:-2][np.argmax(g, 0)].astype(float); ok = g.max(0) > 12
    if ok.sum() < 30: return 0.0
    A = np.c_[np.ones(len(t)), np.sqrt(1 - t ** 2)]; c = np.linalg.lstsq(A[ok], at[ok], rcond=None)[0]; r = np.abs(A @ c - at); good = ok & (r < max(2.0, 2.5 * np.median(r[ok])))
    if good.sum() < 25: return 0.0
    c = np.linalg.lstsq(A[good], at[good], rcond=None)[0]; return float(c[1]) if np.abs(A[good] @ c - at[good]).mean() < 1.6 and abs(c[1]) < H * .03 else 0.0

def level(im, half, mid, depth, y_c, k):
    """Undo the photo's own camera angle, so every level line on the product is level in the picture too."""
    H, W = im.shape[:2]; x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); t = (x - mid[:, None]) / np.maximum(half[:, None], 1); arc = np.sqrt(np.clip(1 - t ** 2, 0, 1))
    up = cv2.GaussianBlur((depth / max(depth[y_c], 1) * (np.arange(H) - H / 2) / (y_c - H / 2)).astype(np.float32).reshape(-1, 1), (1, 9), 0, borderType=cv2.BORDER_REPLICATE)
    return cv2.remap(im, x, (y + k * arc * up).astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

def stripes(base, share=.2):
    """Where a pack that is one smooth colour from top to bottom (a box, a stick) has a band of another colour in its plain sides: a letter printed out to the margin was taken for the body (a stick pack's pale
    band, all round its back). Returns the rows, and the colours without the bands."""
    H = len(base); w = int(H * share) | 1; L = cv2.cvtColor((np.clip(base, 0, 255) / 255).astype(np.float32)[None], cv2.COLOR_BGR2LAB)[0]; p = np.pad(L, ((w // 2, w // 2), (0, 0)), mode="edge"); med = np.median(np.lib.stride_tricks.sliding_window_view(p, w, axis=0), axis=-1); off = np.linalg.norm(L - med, axis=1) > 7; off[:int(H * .08)] = off[int(H * .92):] = False; grown = cv2.dilate(off.astype(np.uint8).reshape(-1, 1), np.ones((max(3, H // 60) | 1, 1), np.uint8)).ravel() > 0
    out = base.astype(np.float32).copy(); y = np.arange(H)
    if grown.any():
        for c in range(3): out[grown, c] = np.interp(y[grown], y[~grown], out[~grown, c])
    return np.where(off)[0], out

def base_rows(im, half, mid, margins=False):
    """Each row's own body colour with the print taken off. The product is split into bands where its colour really changes (a lid, a label's edge); inside a band the colour is a smooth
    curve fitted to the rows, so a row that is mostly print can't pull it. Band edges stay sharp."""
    H = len(half); t = np.r_[np.linspace(-.955, -.9, 128), np.linspace(.9, .955, 128)] if margins else np.linspace(-.8, .8, 256)                  # a flat box keeps its margins free of print
    X = (mid[:, None] + t[None] * half[:, None]).astype(np.float32); s = cv2.remap(im, X, np.repeat(np.arange(H, dtype=np.float32)[:, None], 256, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    row = np.median(s, 1).astype(np.float32)
    if not margins:                                                                      # a dark label's glossy streak lifts the middle value: its true colour is the darker third of what isn't print
        l = s.astype(np.float32).mean(2); dark = np.median(l, 1) < 120; o = np.argsort(l, 1)[:, 64:100]; third = np.take_along_axis(s.astype(np.float32), o[..., None], 1).mean(1); row = np.where(dark[:, None], third, row).astype(np.float32)
    lab = cv2.cvtColor((row / 255)[None], cv2.COLOR_BGR2LAB)[0]; k = max(6, H // 40); step = np.zeros(H)
    for y in range(3, H - 3): a, b = lab[max(0, y - k):y], lab[y:y + k]; step[y] = np.linalg.norm(np.median(a, 0) - np.median(b, 0))
    cuts = [0]
    for y in np.argsort(-step):
        if step[y] < 14: break
        if all(abs(y - c) > k * .7 for c in cuts) and H - y > k * .5: cuts.append(int(y))
    cuts = sorted(cuts) + [H]; out = row.copy(); i = 1
    while i + 2 < len(cuts):                                                             # a thin band with the same colour above and below it is a bar of print, not a part of the product
        u, v, w_ = (np.median(lab[cuts[j]:cuts[j + 1]], 0) for j in (i - 1, i, i + 1))
        if cuts[i + 1] - cuts[i] < H * .07 and np.linalg.norm(u - w_) < 12: del cuts[i:i + 2]; i = max(1, i - 1)
        else: i += 1
    fine = np.linalg.norm(np.diff(lab, axis=0), axis=1)
    for i in range(1, len(cuts) - 1): lo, hi = max(1, cuts[i] - k // 3), min(H - 1, cuts[i] + k // 3); cuts[i] = lo + int(np.argmax(fine[lo - 1:hi - 1]))                         # to the very row
    for a, b in zip(cuts[:-1], cuts[1:]):
        y = np.linspace(-1, 1, b - a); n = b - a; deg = 4 if n > H * .5 else 2 if n > H * .15 else 1 if n > H * .04 else 0; A = np.stack([y ** d for d in range(deg + 1)], 1); w = np.ones(n); g = max(1, n // 60); w[:g] = w[n - g:] = .05 if n > 40 else 1
        for _ in range(25): c = np.linalg.lstsq(A * w[:, None] ** .5, row[a:b] * w[:, None] ** .5, rcond=None)[0]; r = np.linalg.norm(row[a:b] - A @ c, axis=1); sc = max(3.0, 1.5 * np.median(r)); w = 1 / (1 + (r / sc) ** 4); w[:g] *= .05 if n > 40 else 1; w[n - g:] *= .05 if n > 40 else 1
        out[a:b] = A @ c
    return np.clip(out, 0, 255).astype(np.float32)

def align(im, m, base, half, mid):
    """A label's edge is level on the product but may bend a few pixels in the photo: each edge is pulled onto its own row, so it meets the plain side with no step."""
    H, W = m.shape; lab = cv2.cvtColor((base / 255)[None].astype(np.float32), cv2.COLOR_BGR2LAB)[0]; d = np.linalg.norm(lab[3:] - lab[:-3], axis=1); cuts = []; r = max(6, H // 70)
    for y in np.argsort(-d):
        if d[y] < 25: break
        if all(abs(y - c) > 4 * r for c in cuts) and 3 * r < y < H - 3 * r: cuts.append(int(y))
    if not cuts: return im
    t = np.linspace(-.84, .84, 121); X = (mid[:, None] + t[None] * half[:, None]).astype(np.float32); s = cv2.cvtColor(cv2.remap(im, X, np.repeat(np.arange(H, dtype=np.float32)[:, None], 121, 1), cv2.INTER_LINEAR), cv2.COLOR_BGR2LAB).astype(np.float32); s = cv2.GaussianBlur(s, (0, 0), sigmaX=1.5, sigmaY=1.2); shift = {}
    for y in cuts:
        g = np.linalg.norm(s[y - r + 3:y + r + 3] - s[y - r:y + r], axis=2); at = np.argmax(g, 0) - r; ok = g.max(0) > 25
        if ok.sum() < 50: continue
        A = np.stack([np.ones_like(t), t, t ** 2, t ** 4], 1); w = ok.astype(float)
        for _ in range(8): c = np.linalg.lstsq(A * w[:, None] ** .5, at * w ** .5, rcond=None)[0]; w = ok / (1 + ((A @ c - at) / 2) ** 2)
        shift[y] = c
    if not shift: return im
    ys = sorted(shift); x = np.arange(W, dtype=np.float32)[None]; T = np.clip((x - mid[:, None]) / np.maximum(half[:, None], 1), -1, 1); D = np.stack([np.stack([np.ones(W), T[y], T[y] ** 2, T[y] ** 4], 1) @ shift[y] for y in ys]); k = np.r_[0, ys, H - 1]; D = np.vstack([D[:1] * 0, D, D[:1] * 0])
    q = np.arange(H); j = np.clip(np.searchsorted(k, q, side="right") - 1, 0, len(k) - 2); f = ((q - k[j]) / np.maximum(k[j + 1] - k[j], 1))[:, None]; dy = D[j] * (1 - f) + D[j + 1] * f; return cv2.remap(im, np.repeat(x, H, 0), (q[:, None] + dy).astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

def flatten(im, m, base):
    """Take the photo's own light off: the body between the print is brought to its row's colour, print is left as it is. (Darkening the whole spot would grey the print too.)"""
    H, W = m.shape; B = np.repeat(base[:, None], W, 1); lab = lambda a: cv2.cvtColor((np.clip(a, 0, 255) / 255).astype(np.float32), cv2.COLOR_BGR2LAB); I = im.astype(np.float32); d = lab(I) - lab(B)
    k = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0; chroma = np.linalg.norm(d[..., 1:], axis=2); ok = (k & (chroma < 20) & (np.abs(d[..., 0]) < 32)).astype(np.float32); ok = cv2.erode(ok, np.ones((3, 3), np.uint8)); off = (I - B) * ok[..., None]; sx, sy = max(3.0, W * .022), max(2.0, H * .006)
    w = cv2.GaussianBlur(ok, (0, 0), sigmaX=sx, sigmaY=sy); o = cv2.GaussianBlur(off, (0, 0), sigmaX=sx, sigmaY=sy) / np.maximum(w, 1e-3)[..., None]; w2 = cv2.GaussianBlur(ok, (0, 0), sigmaX=sx * 5, sigmaY=sy * 5); o2 = cv2.GaussianBlur(off, (0, 0), sigmaX=sx * 5, sigmaY=sy * 5) / np.maximum(w2, 1e-3)[..., None]
    trust = np.clip(w / .12, 0, 1)[..., None]; o = o * trust + o2 * (1 - trust); far = np.linalg.norm(lab(I) - lab(B + o), axis=2); a = np.clip((far - 8) / 30, 0, 1); a = a * a * (3 - 2 * a); return np.clip(I - o * (1 - a)[..., None], 0, 255).astype(np.uint8)

def bake(front, back, m, half, mid, depth, r0, r1, n, seen_back, height=4096, width=6144, plain=None, rim_at=(.94, .985), ends=.012, lid=0.0, ringed=True):
    H, W = m.shape; hi = int(min(height, H * 3)); wi = int(min(width, hi * 1.5 * max(.6, (half.max() + depth.max()) * np.pi / H / 1.5))) // 4 * 4; wi = max(1024, wi); k = hi / H
    if plain is not None: fl = fr = bl = br = plain                                                         # sides and back nobody photographed: the body colour, print-free
    else: fl, fr = body_colour(front, half, mid); bl, br = body_colour(back, half, mid)
    rf, rb = rings(front, half, mid), rings(back, half, mid); near = max(3, H // 150)
    ring = np.where(np.abs(rf) > 1, rf, 0); both = cv2.dilate((np.abs(rb) > 1).astype(np.uint8).reshape(-1, 1), np.ones((2 * near + 1, 1), np.uint8)).ravel(); ring = ring * both if seen_back else ring   # a real ring is on the back photo too
    if plain is not None:                                                                # with no back photo to confirm it, a ring must cross the middle of the front as well
        t = np.linspace(-.25, .25, 64); X = (mid[:, None] + t[None] * half[:, None]).astype(np.float32); c = np.median(cv2.remap(front, X, np.repeat(np.arange(H, dtype=np.float32)[:, None], 64, 1), cv2.INTER_LINEAR).astype(np.float32).mean(2), 1); w = max(9, H // 40) | 1; pad = np.pad(c, w // 2, mode="edge"); c -= np.median(np.lib.stride_tricks.sliding_window_view(pad, w), axis=-1); ring = np.where((np.sign(c) == np.sign(ring)) & (np.abs(c) > .4 * np.abs(ring)) & (np.abs(ring) > 4), ring, 0)
    if not ringed: ring = ring * 0
    fl, fr, bl, br = (c + ring[:, None] for c in (fl, fr, bl, br)); f, b = grow(front, m, fl, fr), grow(back, m, bl, br); trim = max(2, H * ends)      # back is seen from behind: its left is our right
    rows = np.arange(r0, r1 + 1)
    out = np.zeros((hi, wi, 3), np.float32)
    xs, zs = np.zeros((H, wi), np.float32), np.zeros((H, wi), np.float32)
    for y in rows: X, Z, nz = section(half[y], depth[y], n, wi); xs[y] = (X[:-1] + X[1:]) / 2; zs[y] = (nz[:-1] + nz[1:]) / 2
    xs[:r0], zs[:r0], xs[r1 + 1:], zs[r1 + 1:] = xs[r0], zs[r0], xs[r1], zs[r1]
    for o in range(0, hi, 256):
        q = np.arange(o, min(hi, o + 256)); yy = np.clip((q + .5) / k - .5, r0, r1); y0 = np.floor(yy).astype(int); y1 = np.minimum(y0 + 1, H - 1); w = (yy - y0)[:, None]
        x, nz = xs[y0] * (1 - w) + xs[y1] * w, zs[y0] * (1 - w) + zs[y1] * w; hh, mm = (half[y0] * (1 - w[:, 0]) + half[y1] * w[:, 0]), (mid[y0] * (1 - w[:, 0]) + mid[y1] * w[:, 0]); Y = np.repeat(yy.astype(np.float32)[:, None], wi, 1)
        Y = np.clip(Y, r0 + trim, r1 - trim).astype(np.float32)                  # the last sliver of each end in a photo is edge glare, not product
        F = cv2.remap(f, (mm[:, None] + x).astype(np.float32), Y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).astype(np.float32); B = cv2.remap(b, (mm[:, None] - x).astype(np.float32), Y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        ss = lambda a, c, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (c - a), 0, 1))
        rim = 1 - ss(*rim_at, np.abs(x) / np.maximum(hh[:, None], 1)); wf, wb = (ss(.16, .42, nz) * rim)[..., None], (ss(.16, .42, -nz) * rim)[..., None]; turn = ss(-.5, .5, nz)[..., None]; right = (x > 0)[..., None]
        side_f = np.where(right, fr[y0][:, None], fl[y0][:, None]); side_b = np.where(right, bl[y0][:, None], br[y0][:, None]); body = side_f * turn + side_b * (1 - turn)
        out[q] = F * wf + B * wb + body * (1 - wf - wb)
    if lid:                                                                              # a ribbed lid is ribbed all the way round: its wall repeats from the middle of the photo, mirrored so it meets itself without a step
        n_ = int((r0 + lid * (r1 - r0)) * k); h4 = wi // 8; rel = (np.arange(wi) - wi // 4 + h4) % (4 * h4); out[:n_] = out[:n_][:, (wi // 4 - h4 + np.where(rel < 2 * h4, rel, 4 * h4 - 1 - rel)) % wi]
    out = np.clip(out, 0, 255).astype(np.uint8); after = crisp.sharpen(out, body=plain[np.clip(((np.arange(hi) + .5) / k - .5).round().astype(int), r0, r1)] if plain is not None else None)
    bake.smudges = crisp.smudges(out, after) if after is not out else []                    # no over-sharpening: it drew dark halos round the letters
    return after

def mesh_faults(P, F):
    """Anything wrong with the skin itself: holes, flipped faces, folds. Empty list = sealed and clean."""
    key = np.round(P / (np.ptp(P, 0).max() * 1e-6)).astype(np.int64); _, idx = np.unique(key, axis=0, return_inverse=True); f = idx.ravel()[F.astype(int)]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); u, n = np.unique(e, axis=0, return_counts=True); rev = {(a, b) for a, b in u.tolist()}; bad = []
    open_ = sum((b, a) not in rev for a, b in u.tolist())
    if open_: bad.append(f"{open_} open edges (a hole)")
    if (n > 1).any(): bad.append(f"{int((n > 1).sum())} edges used twice the same way (a fold or flipped face)")
    vol = np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])).sum() / 6
    if vol <= 0: bad.append("inside out")
    return bad
