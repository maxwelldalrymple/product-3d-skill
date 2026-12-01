"""Is the label readable in this picture? Finds the label area, enlarges it 3x (so the reader's own size limit doesn't matter,
only the pixels that are really there), reads it and scores it against the label's words.
Usage: readable.py LABEL.txt IMAGE [IMAGE…] [--box x,y,w,h fractions] [--json]"""
import json, subprocess, sys, tempfile
from pathlib import Path
import cv2
from label_score import score

OCR = Path(__file__).with_name("bin") / "ocr"

def ensure_ocr():
    src = Path(__file__).with_name("ocr.swift")
    if not OCR.exists() or OCR.stat().st_mtime < src.stat().st_mtime:
        OCR.parent.mkdir(exist_ok=True); subprocess.run(["swiftc", "-O", str(src), "-o", str(OCR)], check=True)

def read(paths):
    ensure_ocr()
    out = subprocess.run([str(OCR), *map(str, paths)], capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in out.splitlines() if l.strip()]

def text_of(r): return "\n".join(l["text"] for l in r["lines"])

def readable(image, label, box=None, scale=3):
    im = cv2.imread(str(image)); h, w = im.shape[:2]
    if box: x, y, bw, bh = box; im = im[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)]
    big = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "c.png"; cv2.imwrite(str(f), big); r = read([f])[0]
    s, miss = score(label, text_of(r)); return s, miss, text_of(r)

if __name__ == "__main__":
    a = sys.argv[1:]; box = None
    if "--box" in a: i = a.index("--box"); box = [float(v) for v in a[i + 1].split(",")]; del a[i:i + 2]
    js = "--json" in a; a = [x for x in a if x != "--json"]; label = Path(a[0]).read_text()
    for f in a[1:]:
        s, miss, t = readable(f, label, box)
        print(json.dumps(dict(file=f, score=round(s, 3), missed=miss, text=t)) if js else f"{Path(f).name:24s} {100 * s:5.1f}%  missed: {' '.join(miss[:16])}")
