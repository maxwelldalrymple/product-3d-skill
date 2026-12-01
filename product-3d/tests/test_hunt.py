"""The artifact hunt must find the faults found by eye on a first model, and stay quiet on clean pictures and smooth edges."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "scripts"))
import cv2, numpy as np, hunt

def picture():
    im = np.zeros((400, 400, 3), np.uint8); im[:] = (255, 0, 255); cv2.circle(im, (200, 200), 120, (0, 255, 0), -1); return im

def test_a_clean_picture_is_quiet(): assert hunt.spots(picture(), 1) == []
def test_a_hole_is_found():
    im = picture(); cv2.circle(im, (210, 150), 6, (255, 0, 255), -1); assert [s[0] for s in hunt.spots(im, 1)] == ["hole"]
def test_lining_showing_from_outside_is_found_but_allowed_from_below():
    im = picture(); cv2.circle(im, (200, 200), 6, (0, 0, 255), -1); assert [s[0] for s in hunt.spots(im, 1)] == ["lining showing"] and hunt.spots(im, 1, below=True) == []
def test_a_gap_under_the_sweatband_is_found_from_below():
    im = picture(); cv2.ellipse(im, (200, 260), (60, 10), 0, 0, 180, (255, 0, 0), 3); assert "gap: the back of a part" in [s[0] for s in hunt.spots(im, 1, below=True)]
def test_a_jagged_edge_is_found_and_a_smooth_one_is_not():
    c = lambda n: np.stack([9 * np.sin(np.linspace(-1.5, 1.5, n)), 9 * np.cos(np.linspace(-1.5, 1.5, n)), np.zeros(n)], -1); assert hunt.jagged(c(361)) == 0 and hunt.jagged(c(30)) > 0

def test_a_face_lit_the_wrong_way_is_found_and_mended(tmp_path):
    """a printed box: its floor's lighting was shared with its walls, so slits of it went black."""
    import skin, hunt as h; from build_tube_glb import write_glb
    q = np.float32([[x, y, z] for y in (0, 1) for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * .05; F = np.uint32([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]]); uv = np.zeros((8, 2), np.float32); fn = np.cross(q[F[:, 1]] - q[F[:, 0]], q[F[:, 2]] - q[F[:, 0]]); N = np.zeros_like(q); N[:] = [0, 1, 0]; tex = np.full((8, 8, 3), 200, np.uint8)
    write_glb(tmp_path / "bad.glb", q, N, uv, F, tex); assert any("lit the wrong way" in x["what"] for x in h.faults(tmp_path / "bad.glb", tmp_path / "a"))
    P, N2, U, G = skin.own_light(q, N, uv, F); write_glb(tmp_path / "good.glb", P, N2, U, G, tex); assert not h.faults(tmp_path / "good.glb", tmp_path / "b") and len(G) == len(F) and len(P) == len(N2) == len(U)
