"""Print clarity: soft, wobbly or greyed print fails, and the crisp step mends it without fattening thin letters."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1] / "scripts"))
import cv2, numpy as np, crisp, skin

GREEN = (60, 72, 20)
def label(soft=0.0, grey=False, wobble=0.0):
    """A drawn label: a big word and a small line, white on green, enlarged and blurred the way a small photo is."""
    im = np.full((900, 1400, 3), GREEN, np.uint8); cv2.putText(im, "NO1", (120, 420), cv2.FONT_HERSHEY_SIMPLEX, 12, (250, 250, 250), 44, cv2.LINE_AA); cv2.putText(im, "Whole Food Dietary Supplement", (120, 700), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (250, 250, 250), 5, cv2.LINE_AA)
    if wobble: y = np.repeat(np.arange(900, dtype=np.float32)[:, None], 1400, 1); x = np.repeat(np.arange(1400, dtype=np.float32)[None], 900, 0) + wobble * np.sin(y / 5); im = cv2.remap(im, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if grey: g = (1 - .3 * np.linspace(0, 1, 1400))[None, :, None]; m = (im.min(2, keepdims=True) > 100); im = np.where(m, im * g, im).astype(np.uint8)
    return cv2.GaussianBlur(im, (0, 0), soft) if soft else im
ALL = np.ones((900, 1400), np.uint8)

def test_soft_print_fails_and_the_crisp_step_mends_it():
    before, after = label(3), crisp.sharpen(label(3)); assert crisp.edge_width(before, reach=12)[0] > 5 and crisp.edge_width(after, reach=12)[0] <= 2.8 and crisp.edge_width(after, reach=12)[1] <= 3.9
def test_thin_letters_keep_their_weight_and_the_label_its_colour():
    true, after = label(), crisp.sharpen(label(2.4)); t, a = (i[..., 0] > 150 for i in (true, after)); assert abs(a[620:760].sum() / t[620:760].sum() - 1) < .14 and (t & a).sum() / (t | a).sum() > .9; assert np.abs(after[800:, 100:1300].astype(int) - GREEN).max() <= 3
def test_greyed_white_ink_is_found_and_made_one_white():
    assert crisp.ink_spread(label(2, grey=True)) > 8 and crisp.ink_spread(crisp.sharpen(label(2, grey=True))) <= 8
def test_wobbly_letters_are_found():
    a, b = crisp.wobble(label(1, wobble=2.5), ALL), crisp.wobble(label(1), ALL); assert a > b * 1.3 and a > b + .06
def test_a_fold_with_a_soft_sheen_is_not_turned_into_print():
    im = label(2).astype(np.float32); y, x = np.mgrid[:900, :1400]; im += (np.exp(-((x - 1000) / 120) ** 2 - ((y - 560) / 60) ** 2) * 70)[..., None]; im = im.clip(0, 255).astype(np.uint8); o = crisp.sharpen(im); assert np.abs(o[500:620, 900:1100].astype(int) - im[500:620, 900:1100]).max() <= 6
def test_print_rows_follow_the_models_own_rows():
    H = 2000; y = np.arange(H); rng = np.random.default_rng(1); half = 500 + rng.normal(0, 3, H); mid = 600 + rng.normal(0, 3, H); h, m, d = skin.steady(half, mid, half * .4, 10, H - 10); ys = skin.mesh_rows(H, 10, H - 10); assert np.allclose(h[ys], half[ys]) and np.abs(np.diff(m, 2)).max() < 1e-3 and np.abs(m[20:-20] - 600).max() < 1 and np.abs(np.interp(y, ys, half[ys])[10:-10] - h[10:-10]).max() < 1e-9
def test_a_crisp_label_is_left_alone(): im = label(); assert np.abs(crisp.sharpen(im).astype(int) - im).mean() < 3

def test_stickers_stay_as_the_photo_has_them_and_big_letters_grow_no_smudges():
    im = label(3); cv2.circle(im, (1250, 700), 90, (10, 210, 90), -1); cv2.putText(im, "NEW", (1195, 715), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 30, 20), 4, cv2.LINE_AA); im = cv2.GaussianBlur(im, (0, 0), 2); o = crisp.sharpen(im, body=np.repeat(np.float32([GREEN]), 900, 0)); assert np.abs(o[640:760, 1190:1310].astype(int) - im[640:760, 1190:1310]).mean() < 3
    f = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 10); assert np.abs(f(o) - f(im))[:560].max() < 40          # (small thin letters do get whiter; the big ones must not change)

def test_a_labels_own_border_is_left_alone():
    im = label(); im[:90] = (222, 222, 222); body = np.repeat(np.float32([GREEN]), 900, 0); body[:90] = 222; im = cv2.GaussianBlur(im, (0, 0), 3); o = crisp.sharpen(im, body=body); assert np.abs(o[84:96].astype(int) - im[84:96]).max() <= 3

def test_a_smudge_by_a_letter_and_a_wrecked_sticker_are_found():
    """The first crisp pouch had both, with every check green."""
    im = label(3); good = crisp.sharpen(im, body=np.repeat(np.float32([GREEN]), 900, 0)); assert crisp.smudges(im, good) == []
    bad = good.copy(); cv2.ellipse(bad, (1250, 250), (40, 60), 0, 0, 360, (150, 160, 150), -1); assert crisp.smudges(im, bad)
    st = good.copy(); cv2.circle(st, (1250, 700), 60, (10, 210, 90), -1); gone = st.copy(); cv2.circle(gone, (1250, 700), 60, (140, 140, 140), -1); assert crisp.smudges(st, gone)
