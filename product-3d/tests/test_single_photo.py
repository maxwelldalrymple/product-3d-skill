"""Products made from one photo : the faults the first builds had must not come back."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "scripts"))
import cv2, numpy as np, skin, twin

H, W = 900, 500; HALF, MID = np.full(H, 200.0), np.full(H, 250.0)
def pack(body=(60, 70, 20), white_to=200):
    im = np.full((H, W, 3), 255, np.uint8); im[:, 50:450] = body; im[:white_to, 50:450] = 235; return im
MASK = np.zeros((H, W), np.uint8); MASK[:, 50:450] = 255

def test_big_print_never_colours_the_sides():
    im = pack(white_to=0); cv2.rectangle(im, (70, 300), (430, 340), (245, 245, 245), -1); b = skin.base_rows(im, HALF, MID); assert np.abs(b - (60, 70, 20)).max() < 12
def test_a_label_edge_stays_sharp_on_the_back():
    b = skin.base_rows(pack(), HALF, MID); assert np.abs(b[190] - 235).max() < 8 and np.abs(b[212] - (60, 70, 20)).max() < 12
def test_a_box_takes_its_sides_from_its_margins():
    im = pack(white_to=0); cv2.rectangle(im, (90, 100), (410, 500), (250, 250, 250), -1); assert np.abs(skin.base_rows(im, HALF, MID, True) - (60, 70, 20)).max() < 12
def test_taking_the_light_off_leaves_white_print_white():
    im = pack(white_to=0).astype(np.float32); im += 45 * np.exp(-((np.arange(W) - 180) / 60) ** 2)[None, :, None]; cv2.rectangle(im, (170, 400), (190, 480), (240, 240, 240), -1); im = im.clip(0, 255).astype(np.uint8); b = np.full((H, 3), (60, 70, 20), np.float32); f = skin.flatten(im, MASK, b)
    assert f[420:460, 175:186].min() > 215 and np.abs(f[700, 180].astype(int) - f[700, 350]).max() < 14
def test_dark_green_products_are_whole_in_the_checks():
    im = np.full((300, 200, 3), twin.BG, np.uint8); im[50:250, 50:150] = (64, 52, 10); _, m = twin.inside(im); assert m.all() and m.shape == (200, 100)
def test_a_bent_label_edge_is_pulled_level():
    im = np.full((H, W, 3), 235, np.uint8); x = np.arange(W); t = (x - 250) / 200
    for c in range(50, 450): im[int(round(400 + 6 * t[c] ** 2)):, c] = (60, 70, 20)
    b = np.full((H, 3), 235, np.float32); b[402:] = (60, 70, 20); a = skin.align(im, MASK, b, HALF, MID); e = [int(np.argmax(a[:, c, 0] < 150)) for c in (100, 250, 400)]; assert max(e) - min(e) <= 2
