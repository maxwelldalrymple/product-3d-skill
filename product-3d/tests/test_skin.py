"""Faults found by eye on a first model, kept so they can never come back: an open top, a fold, a line down the side,
print smeared onto a side, background showing at the rim, a lid line that stops half way."""
import sys
from pathlib import Path
import cv2, numpy as np, pytest
P = Path(__file__).resolve().parents[1] / "scripts"; sys.path.insert(0, str(P))
import skin

H, W = 400, 200
def flat(colour=(200, 220, 235)): im = np.full((H, W, 3), 255, np.uint8); im[10:390, 20:180] = colour; return im
MASK = np.zeros((H, W), np.uint8); MASK[10:390, 20:180] = 255

def made(n=2.0, depth=None):
    half, mid, r0, r1 = skin.outline(MASK); d = half * .6 if depth is None else depth(half, r0, r1)
    return half, mid, r0, r1, d, skin.mesh(half, d, r0, r1, n)

@pytest.mark.parametrize("n", [2.0, 4.0, 12.0])
def test_sealed_for_every_cross_section(n): V, _, F, _ = made(n)[-1]; assert skin.mesh_faults(V, F) == []
def test_a_tube_is_sealed_and_its_crimp_is_flat_and_even():
    half, mid, r0, r1, d, (V, _, F, _) = made(depth=lambda h, a, b: skin.tube_depth(h, b - 60, a, b, True, 3.0)); assert skin.mesh_faults(V, F) == []
    assert np.ptp(d[r0 + 1:r0 + 6]) < 1.0 and (np.diff(d[r0:r1 - 60]) > -.35).all()                 # no pinched neck: it only ever widens toward the cap
def test_open_top_fold_and_inside_out_are_caught():
    V, _, F, _ = made()[-1]; assert "hole" in skin.mesh_faults(V, F[:-100])[0]; G = F.copy(); G[:40] = G[:40, ::-1]; assert skin.mesh_faults(V, G); assert "inside out" in skin.mesh_faults(V, F[:, ::-1])
def test_the_wrap_line_has_one_normal():
    V, _, F, _ = made()[-1]; n = skin.normals(V, F); K = 161; assert np.abs(n[0:K * 50:K] - n[K - 1:K * 50:K]).max() < 1e-6

def baked(front, back=None, n=2.0):
    half, mid, r0, r1, d, _ = made(n); return skin.bake(front, back if back is not None else front, MASK, half, mid, d, r0, r1, n, True)
def test_no_line_where_the_photos_meet_and_no_background():
    shade = .62 + .38 * np.sqrt(np.clip(1 - np.linspace(-1, 1, 160) ** 2, 0, 1)); dark = flat(); dark[10:390, 20:180] = (dark[10:390, 20:180] * shade[None, :, None]).astype(np.uint8)   # a photo of a round product, with its usual dark rims
    half, mid, *_ = skin.outline(MASK); t = baked(skin.even_light(dark, MASK, half, mid)); row = t[len(t) // 3: 2 * len(t) // 3].astype(float).mean(0).mean(1)
    k = cv2.GaussianBlur(row.astype(np.float32).reshape(1, -1), (0, 0), 4).ravel(); assert np.abs(row - k).max() < 2 and abs(row[0] - row[-1]) < 1.5 and np.ptp(row) < 40 and t.max() < 250       # smooth all the way round, and white never bleeds in
def test_print_never_reaches_a_side_nobody_photographed():
    f = flat(); f[150:170, 20:180] = (20, 20, 200); t = baked(f, flat()); w = t.shape[1]; y = int(len(t) * .4); assert np.abs(t[y - 3:y + 3, :w // 60].astype(int).mean((0, 1)) - [200, 220, 235]).max() < 25   # the left side stays body colour, not the red bar
def test_a_lid_line_runs_all_the_way_round():
    f = flat(); f[330:333, 20:180] = (110, 125, 135); t = baked(f); k = len(t) / H; band = t[int(327 * k):int(336 * k)].astype(float).mean(2).min(0); assert band.max() < 200, "the line fades out somewhere round the product"
def test_rounded_end_is_smooth_even_when_the_crop_is_ragged():
    m = np.zeros((H, W), np.uint8); cv2.ellipse(m, (100, 120), (80, 118), 0, 180, 360, 255, -1); m[120:390, 20:180] = 255; m[2:5, 60:140:3] = 0
    half, _, r0, _ = skin.outline(m); s = np.diff(half[r0:r0 + 60] ** 2); assert (s > -60).all() and np.abs(np.diff(s)).max() < 900
def test_printed_stripes_survive():
    f = flat(); f[:, [x for x in range(40, 160) if (x // 4) % 2]] = (190, 205, 232); half, mid, *_ = skin.outline(MASK); g = skin.even_light(f, MASK, half, mid).astype(float).mean(2)[200, 60:140]; assert np.ptp(g) > .7 * np.ptp(f.astype(float).mean(2)[200, 60:140])
def test_real_colour_areas_are_not_evened_away():
    f = flat(); f[:, 100:180] = (60, 60, 200); half, mid, *_ = skin.outline(MASK); g = skin.even_light(f, MASK, half, mid); assert np.abs(g[200, 140].astype(int) - [60, 60, 200]).max() < 30

def test_a_letter_printed_to_the_margin_leaves_no_band_round_the_sides():
    """a stick pack: the white bar of its Z reached the margin and became a pale band right round the back."""
    y = np.linspace(0, 1, 2000)[:, None]; base = np.float32([110, 80, 90]) * (1 - y) + np.float32([40, 90, 150]) * y; bad = base.copy(); bad[950:1030] = bad[950:1030] * .5 + 110; n, out = skin.stripes(bad); assert len(n) > 60 and np.abs(out - base).max() < 4 and len(skin.stripes(base)[0]) == 0 and len(skin.stripes(out)[0]) == 0
