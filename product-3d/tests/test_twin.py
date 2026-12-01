"""The pack builder on made-up products (nothing real, nothing downloaded). Run: python -m pytest product-3d/tests -q"""
import json, socket, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pytest
from PIL import Image, ImageDraw, ImageFont
P = Path(__file__).resolve().parents[1] / "scripts"; sys.path.insert(0, str(P))
import ingest, twin
from label_score import score

FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
def label(w, h, lines, bg):
    im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im); y = int(h * .12)
    for t, size in lines: f = ImageFont.truetype(FONT, int(h * size)); d.text((w / 2, y), t, font=f, fill=(25, 25, 40), anchor="ma"); y += int(h * size * 1.35)
    return np.array(im)[..., ::-1].copy()
FRONT = [("NORVIK", .11), ("cold brew", .07), ("oat and vanilla", .045), ("330 mL", .05), ("shake well before opening", .03), ("keep refrigerated", .03)]
BACK = [("INGREDIENTS", .05), ("water, oats, coffee beans,", .03), ("vanilla extract, sea salt", .03), ("best served very cold", .03), ("recycle this container", .03), ("made by hand in small batches", .03)]
def on_white(im, pad=80): return cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
def can(lines):
    im = label(560, 1000, lines, (120, 190, 200)).astype(float); x = np.linspace(-1, 1, 560); return on_white((im * (.45 + .55 * np.sqrt(1 - .97 * x ** 2))[None, :, None]).astype(np.uint8))
def box(lines): return on_white(label(700, 1000, lines, (230, 200, 120)))

def run(tmp, files, *args):
    s = tmp / "src"; s.mkdir()
    for n, im in files.items(): cv2.imwrite(str(s / n), im)
    r = subprocess.run([sys.executable, str(P / "twin.py"), str(s), str(tmp / "out"), *args], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-600:]
    return json.loads((tmp / "out/twin.json").read_text())

@pytest.mark.parametrize("make,shape", [(can, "round"), (box, "box")])
def test_shape_front_back_and_print(tmp_path, make, shape):
    t = run(tmp_path, {"b.png": make(BACK), "a.png": make(FRONT)}, "--height-cm", "12")
    assert t["shape"] == shape and t["front"]["file"].endswith("a.png") and t["back"]["file"].endswith("b.png"), t
    bad = [c for c in t["checks"] if not c["ok"]]; assert not bad, bad
    assert abs(t["height_cm"] - 12) < 1e-6 and t["printed_ml"] == 330
    assert t["unseen"] == ([] if shape == "round" else ["sides and depth"])
    for f in ("model.glb", "model_far.glb", "label_front.png", "checks/sheet.jpg"): assert (tmp_path / "out" / f).stat().st_size > 1000

def test_an_unseen_back_is_left_plain_and_said_so(tmp_path):
    t = run(tmp_path, {"a.png": can(FRONT)}); assert t["back"] is None and "back" in t["unseen"] and "estimated" in t["size_how"]
    c = cv2.imread(str(tmp_path / "out/checks/back_large.png")); assert score("NORVIK cold brew vanilla", twin.read_crop(twin.inside(c)[0], 1))[0] == 0   # the front's print is never copied round the back

def test_same_input_same_twin(tmp_path):
    a, b = tmp_path / "1", tmp_path / "2"; a.mkdir(); b.mkdir(); run(a, {"a.png": box(FRONT)}); run(b, {"a.png": box(FRONT)})
    assert (a / "out/model.glb").read_bytes() == (b / "out/model.glb").read_bytes()

def test_another_design_and_lifestyle_shots_dont_win(tmp_path):
    im = can(FRONT); other = can([("OTHERBRAND", .14), ("orange soda", .08)])
    f, _, _ = twin.choose([p for p in (_study(tmp_path, n, i) for n, i in (("o.png", other), ("a.png", im), ("a2.png", cv2.resize(im, None, fx=.9, fy=.9)))) if p]); assert Path(f["file"]).name == "a.png"
def _study(tmp, n, im): cv2.imwrite(str(tmp / n), im); return twin.study(tmp / n, tmp)

def test_video_in(tmp_path):
    s = tmp_path / "src"; s.mkdir(); cv2.imwrite(str(tmp_path / "a.png"), can(FRONT))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(tmp_path / "a.png"), "-vf", "zoompan=z='1+0.0005*on':d=48:s=720x1160:fps=24,format=yuv420p", "-frames:v", "48", "-crf", "10", str(s / "v.mp4")], check=True)
    r = subprocess.run([sys.executable, str(P / "twin.py"), str(s), str(tmp_path / "out")], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-600:]
    t = json.loads((tmp_path / "out/twin.json").read_text()); assert t["shape"] == "round" and any("NORVIK" in x for x in t["front"]["text"])

def test_no_product_fails_clearly(tmp_path):
    (tmp_path / "src").mkdir(); cv2.imwrite(str(tmp_path / "src/blank.png"), np.full((600, 600, 3), 255, np.uint8))
    r = subprocess.run([sys.executable, str(P / "twin.py"), str(tmp_path / "src"), str(tmp_path / "out")], capture_output=True, text=True); assert r.returncode and json.loads((tmp_path / "out/status.json").read_text())["stage"] == "failed"

def test_links_are_public_only():
    for u in ("file:///etc/passwd", "http://127.0.0.1:8000/api", "http://localhost/x", "http://169.254.169.254/latest", "http://10.0.0.5/a.jpg", "http://user@example.com/a.jpg", "ftp://example.com/a.jpg", "http://example.com:22/"):
        with pytest.raises((ingest.Refused, OSError)): ingest.check(u)
    with pytest.raises((ingest.Refused, OSError)): ingest.Redirects().redirect_request(None, None, 302, "", {}, "http://127.0.0.1/x")

def test_a_second_link_keeps_the_first_ones_note(tmp_path):
    (tmp_path / "sources.json").write_text('{"link": "a", "files": []}')            # the first version wrote one object
    for u in "bc": ingest.note(tmp_path, u, [])
    assert [x["link"] for x in json.loads((tmp_path / "sources.json").read_text())] == ["a", "b", "c"]

def test_page_pictures():
    h = '<meta property="og:image" content="/og.jpg"><script type="application/ld+json">{"@graph":[{"@type":"Product","image":["https://s.example/1.jpg",{"url":"https://s.example/2.jpg"}]}]}</script>'
    assert ingest.page_pictures(h, "https://s.example/p/1") == ["https://s.example/1.jpg", "https://s.example/2.jpg", "https://s.example/og.jpg"]
