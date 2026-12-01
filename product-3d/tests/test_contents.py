"""Scoops, softgels and boxes of sticks: the shapes stay sensible and the checks catch a wrong one."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "scripts"))
import cv2, numpy as np, contents, contents_check

def test_a_cup_wall_is_closed_and_never_thinner_than_half_its_thickness():
    p = np.array(contents.cup(contents.scoop_bowl(2.2, 2.45), .13)); assert p[0, 0] == 0 and p[-1, 0] == 0 and (p[:, 0] >= 0).all(); o, i = p[:60], p[-60:][::-1]; d = np.array([np.hypot(*(o - q).T).min() for q in i[2:-2]]); assert d.min() > .065
def test_a_handle_never_reaches_into_the_bowl():
    h = np.array(contents.handle([1.9, 2.4, 5, 10.8], [1.08, .73, .74, 1.0], 2.12, .47, .1)); assert np.hypot(*h.T).min() > 2.11 and abs(h[:, 0].max() - 11.27) < .03
def test_a_softgel_is_closed_and_has_its_size(tmp_path):
    contents.build_softgel(dict(length=2.1, diameter=.84, blunt=2.7, tint=[1, .8, .1], tint_cm=.7, amber_from=.76, amber_rgb=[255, 212, 96], rim=[1, .5, .04]), tmp_path); v = np.load(tmp_path / "softgel.npz")["V"]; s = np.ptp(v, 0); assert abs(s[0] - 2.1) < .01 and abs(s[1] - .84) < .02 and np.ptp(v[:160], 0).max() < 1e-9 and np.ptp(v[-160:], 0).max() < 1e-9
def test_thirty_sticks_stand_apart_and_inside():
    at = np.array(contents.build_open_box(dict(box="b", stick="s", box_cm=[10.35, 16.9, 9.0], across=4, deep=8, count=30, stick_cm=[2.6, 14.9], above=6.1), None)["parts"][1]["at"]); assert len(at) == 30 and np.abs(at[:, 2]).max() < 4.5 - .55 and min(np.hypot(*(a[[0, 2]] - b[[0, 2]])) for i, a in enumerate(at) for b in at[:i]) > 1.0
def test_the_outline_check_fails_a_wrong_scoop(tmp_path):
    rec = dict(bowl_r=2.2, span_cm=13.45); ring = contents.handle([1.9, 2.4, 5, 10.8], [1.08, .73, .74, 1.0], 2.12, .45, .1); s = 40; a = np.zeros((220, 620, 4), np.uint8); c = np.array([40 + 88, 110]); m = np.zeros((220, 620), np.uint8); cv2.circle(m, tuple(int(v) for v in c), 88, 255, -1); cv2.fillPoly(m, [np.round(c + np.array(ring) * s).astype(np.int32)], 255); a[..., 3] = m; f = tmp_path / "p.png"; cv2.imwrite(str(f), a)
    P = [dict(name="handle", outline=ring)]; fat = [dict(name="handle", outline=[(x, z * 1.5) for x, z in ring])]; assert contents_check.outline_share(P, rec, f) > .97 > contents_check.outline_share(fat, rec, f)

def card_and_pill(tmp_path, middle, edge, keep):
    """A drawn stand-in for blender_through.py's two pictures."""
    c = np.full((600, 1000, 3), 220.0); c[:, (np.arange(1000) // 90) % 2 == 1] = 42; a = c.copy(); m = np.zeros((600, 1000), np.uint8); cv2.ellipse(m, (500, 300), (370, 150), 0, 0, 360, 1, -1); d = cv2.distanceTransform(m, cv2.DIST_L2, 5); lit = c[..., 0] > 150; g = np.array(middle) * 190; a[(m > 0) & lit] = g; a[(m > 0) & ~lit] = g * (1 - keep); a[(m > 0) & (d < 14)] = np.array(edge) * 210
    p, q = tmp_path / "through.png", tmp_path / "through_card.png"; cv2.imwrite(str(p), a[..., ::-1]); cv2.imwrite(str(q), c[..., ::-1]); return contents_check.through(p, q)
def test_the_see_through_check_tells_a_pale_softgel_from_the_orange_and_the_solid_one(tmp_path):
    keep, col, edge = card_and_pill(tmp_path, (1, .92, .47), (1, .72, .25), .6); assert keep > .35 and abs(col[1] - .93) < .1 and abs(col[2] - .48) < .1 and edge[1] < col[1] - .08
    assert abs(card_and_pill(tmp_path, (1, .8, .27), (1, .85, .5), .6)[1][2] - .48) > .1          # the first version (far too orange)
    assert card_and_pill(tmp_path, (1, .92, .47), (1, .72, .25), .05)[0] < .35                  # solid yellow: nothing shows through

def test_a_logo_outline_that_crosses_itself_is_untangled():
    import bottle; sq = [(0, 0), (10, 0), (10, 10), (5, 10), (5.4, 9.6), (4.9, 9.6), (5.1, 10), (0, 10)]; q = bottle.untangle(sq); P = np.float32(q); assert abs(cv2.contourArea(P) - 100) < 1 and len(bottle.untangle([(0, 0), (4, 0), (4, 4), (0, 4)])) == 4
def test_a_bottle_wall_is_closed_and_holds_what_it_says(tmp_path):
    import bottle; rec = dict(outside=[[0, .2, 0], [2.8, 0, .3], [3.3, .5, .4], [3.3, 16.5, .4], [2.5, 17.2, .1], [2.5, 19.4, 0]], inside=[[0, .4, 0], [2.6, .3, .3], [3.12, .8, .4], [3.12, 16.4, .4], [2.33, 17, .1], [2.33, 19.4, 0]], thread=dict(y0=18, pitch=.43, turns=2.6, high=.11, half=.13, min_r=2.3)); bottle.walls(rec, tmp_path); Z = np.load(tmp_path / "wall.npz"); V, w = Z["V"], int(Z["w"]); assert np.abs(V[:w, [0, 2]]).max() == 0 == np.abs(V[-w:, [0, 2]]).max() and 2.6 < np.hypot(V[:, 0], V[:, 2])[(V[:, 1] > 17.9) & (V[:, 1] < 19.3)].max() < 2.63
    i = bottle.dense(bottle.rounded(rec["inside"]), .02); ml = float(np.sum(np.pi * ((i[1:, 0] + i[:-1, 0]) / 2) ** 2 * np.diff(i[:, 1]))); assert 480 < ml < 580          # the page says 500 ml
def test_a_clear_bottle_of_the_wrong_shape_fails_its_outline(tmp_path):
    im = np.zeros((800, 400, 4), np.uint8); im[50:750, 100:300] = 255; f = tmp_path / "p.png"; cv2.imwrite(str(f), im); rec = lambda r: dict(outline=dict(base_row=800), solids=[], outside=[[0, 0, 0], [r, 0, 0], [r, 7, 0], [0, 7, 0]]); assert contents_check.bottle_outline(rec(1.0), f) > .98 > .9 > contents_check.bottle_outline(rec(1.2), f)
