"""Checks for what comes inside a pack (contents.py + blender_parts.py). Usage: contents_check.py RECIPE.json OUT_DIR"""
import json, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np, hunt
import crisp
from label_score import score
from readable import ensure_ocr, OCR

def readable(png, ws):
    """Share of these words the Mac's own reader finds in a picture (best of three sizes)."""
    ensure_ocr(); im = cv2.imread(str(png)); best = (0.0, ws)
    with tempfile.TemporaryDirectory() as d:
        for k in (1, .75, .5):
            f = f"{d}/{k}.png"; cv2.imwrite(f, cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)); r = subprocess.run([str(OCR), f], capture_output=True, text=True, timeout=90); best = max(best, score("\n".join(ws), "\n".join(x["text"] for l in r.stdout.splitlines() if l.strip() for x in json.loads(l)["lines"])), key=lambda b: b[0])
    return best

def outline_share(parts, rec, photo):
    """The scoop seen straight from above against the brand's see-through photo of it: share of the two outlines that agrees."""
    a = cv2.imread(str(photo), -1); m = (a[..., 3] > 240).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + st[1:, 4].argmax(); x, y, w, h, _ = st[k]; m = lab[y:y + h, x:x + w] == k; s = w / rec["span_cm"]; o = np.zeros((h + 40, w + 40), np.uint8); c = np.array([20 + rec["bowl_r"] * s, 20 + h / 2])
    cv2.circle(o, tuple(int(round(v * 16)) for v in c), int(round(rec["bowl_r"] * s * 16)), 1, -1, cv2.LINE_8, 4); hd = next(p for p in parts if p["name"] == "handle"); cv2.fillPoly(o, [np.round((c + np.array(hd["outline"]) * s) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    for q in hd.get("holes", []): cv2.fillPoly(o, [np.round((c + np.array(q) * s) * 16).astype(np.int32)], 0, cv2.LINE_8, 4)
    best = 0.0; M = np.zeros_like(o); M[20:20 + h, 20:20 + w] = m
    for dx in range(-5, 6):
        for dy in range(-5, 6): q = np.roll(o, (dy, dx), (0, 1)) > 0; best = max(best, (q & (M > 0)).sum() / (q | (M > 0)).sum())
    return best

def through(pic, card):
    """How a see-through part looks over a striped card (blender_through.py): what share of the stripes' contrast comes through its middle, the colour it gives white there, and the colour of its edge."""
    a, c = (cv2.imread(str(f)).astype(np.float32)[..., ::-1] for f in (pic, card)); m = (np.abs(a - c).max(2) > 14) & ((a.max(2) - a.min(2)) > 30); m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25))); n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + st[1:, 4].argmax(); x, y, w, h, _ = st[k]; m = lab == k
    mid = np.zeros_like(m); mid[y + int(.38 * h):y + int(.62 * h), x + int(.3 * w):x + int(.7 * w)] = True; lum = lambda q: q @ np.array([.3, .59, .11]); L, C = lum(a), lum(c); lt, dk = mid & (C > 150), mid & (C < 80); keep = (L[lt].mean() - L[dk].mean()) / (C[lt].mean() - C[dk].mean()); col = np.median(a[lt], 0) / np.median(c[lt], 0)
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); e = np.median(a[(d > 1) & (d < .03 * h)], 0); return float(keep), [float(v / col[0]) for v in col], [float(v / e[0]) for v in e]

def bottle_outline(rec, photo):
    """A clear bottle's recipe seen from the side against the brand's cut-out photo of it: share of the two outlines that agrees."""
    import bottle
    a = cv2.imread(str(photo), -1); m = (a[..., 3] > rec["outline"].get("alpha", 60)).astype(np.uint8); m[rec["outline"]["base_row"]:] = 0; n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + st[1:, 4].argmax(); x, y, w, h, _ = st[k]; m = cv2.morphologyEx((lab == k).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15)))[y:y + h, x:x + w] > 0
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); f = np.zeros(m.shape, np.uint8); cv2.drawContours(f, c, -1, 1, -1); f = cv2.copyMakeBorder(f, 0, 0, w // 2, w // 2, cv2.BORDER_CONSTANT, value=0); w = f.shape[1]; tops = [np.array(bottle.rounded(q["profile"])) for q in rec["solids"] if q["name"] in ("lid", "liner")] + [bottle.rounded(rec["outside"])]; top = max(p[:, 1].max() for p in tops); Y = top * (1 - (np.arange(h) + .5) / h); r = np.zeros(h)
    for p in tops:
        q = bottle.dense(p, .01); i = np.clip(np.round((top - q[:, 1]) / top * h).astype(int), 0, h - 1); np.maximum.at(r, i, q[:, 0])
    r = np.maximum(r, np.array([r[max(0, i - 1):i + 2].max() for i in range(h)])); s = h / top; mid = (w - 1) / 2; X = np.abs(np.arange(w)[None] - mid); o = X <= r[:, None] * s; return float(((f > 0) & o).sum() / ((f > 0) | o).sum())

def main():
    rp, out = Path(sys.argv[1]), Path(sys.argv[2]); rec = json.loads(rp.read_text()); C = []; add = lambda w, ok, d: C.append(dict(check=w, ok=bool(ok), detail=d)); f = json.loads((out / "facts.json").read_text()); P = json.loads((out / "parts.json").read_text())["parts"]
    bad = {k: v for k, v in f["open_edges"].items() if v}; add("Every part is sealed", not bad, "; ".join(f"{k}: {v} open edges" for k, v in bad.items()) or "no open edges")
    box = out / "box_only.glb"; found, n = hunt.pictures(box if rec["kind"] == "open_box" else out / "model.glb", out / "checks" / "hunt", allow={**rec.get("hunt", {}), **({"pocket": False} if rec["kind"] == "open_box" else {})}); allow = 1 if rec["kind"] == "printed_scoop" else 0; per = {}; [per.setdefault(x["view"], []).append(x) for x in found if x["what"] == "hole"]; found = [x for x in found if not (allow and x["what"] == "hole" and len(per[x["view"]]) == 1)] + (hunt.faults(out / "model.glb", out / "checks" / "hunt_whole", rec.get("hunt")) if rec["kind"] == "open_box" else []); add(f"Artifact hunt: no holes or gaps from {n} directions" + (", besides the scoop's own hanging hole" if allow else " (the box alone, then box and sticks together)" if rec["kind"] == "open_box" else ""), not found, f"{len(found)} spots; see checks/hunt/found.jpg" if found else "clean")
    if f["poke_cm"] is not None: add("No stick goes through the box", f["poke_cm"] <= 0, f"{-f['poke_cm']:.2f} cm clear" if f["poke_cm"] <= 0 else f"{f['poke_cm']:.2f} cm through a wall"); add("Thirty sticks, as printed on the box", rec["count"] == 30, str(rec["count"]))
    if rec.get("outline_photo"): s = outline_share(P, rec, Path(rec["src"]) / rec["outline_photo"]); add("Outline from above matches the photo", s >= .97, f"{100 * s:.1f}% the same")
    for t in sorted(out.glob("handle.png")): mid, worst = crisp.edge_width(cv2.imread(str(t)), reach=12); add("Print edges are sharp close up", mid <= 2.8 and worst <= 3.9, f"an edge takes {mid:.1f} points of the print, the worst tenth {worst:.1f} (at most 2.8 and 3.9)")
    if rec["kind"] == "clear_bottle" and rec.get("outline"): s = bottle_outline(rec, rec["outline"]["photo"]); add("Outline matches the photo", s >= .97, f"{100 * s:.1f}% the same")
    for v, ws in rec.get("reads", {}).items(): s, miss = readable(out / "checks" / f"{v}.png", ws); add(f"The {v} reads: {', '.join(ws)}", s >= .95, f"{100 * s:.0f}% of the words" + (f"; missed {' '.join(miss)}" if miss else ""))
    if rec.get("ratio"): a, b, want, tol = rec["ratio"]; got = f["size_cm"][a] / f["size_cm"][b]; add("Proportions match the photos", abs(got - want) <= tol, f"{got:.2f} to 1 (photos: {want} ± {tol})")
    if rec.get("through"):                                                                # on a plain grey background a solid-looking pill passes
        subprocess.run(["blender", "-b", "-P", str(Path(__file__).parent / "blender_through.py"), "--", str(out / "model.glb"), str(out / "checks" / "through.png"), "48"], check=True, capture_output=True)
        keep, col, edge = through(out / "checks" / "through.png", out / "checks" / "through_card.png"); T = rec["through"]; add("You can see through it", keep >= T["keep"], f"{100 * keep:.0f}% of a striped card's contrast comes through the middle (at least {100 * T['keep']:.0f}%)"); ok = all(abs(g - w) <= T["tol"] for g, w in zip(col[1:], T["middle"])); add("The middle is as pale as in the photo", ok, f"green {col[1]:.2f}, blue {col[2]:.2f} of red (photo: {T['middle'][0]}, {T['middle'][1]} ± {T['tol']})"); add("The edge is amber, darker than the middle", edge[1] < col[1] - .08 and edge[2] < col[2], f"green {edge[1]:.2f} of red at the edge, {col[1]:.2f} in the middle")
    mb = (out / "model.glb").stat().st_size / 1e6; add("The file is small enough to use (40 MB)", mb <= 40, f"{mb:.1f} MB"); r = dict(ok=all(c["ok"] for c in C), checks=C, size_cm=f["size_cm"], unseen=rec.get("unseen", []), size_how=rec.get("size_how", "")); (out / "check.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1)); sys.exit(0 if r["ok"] else 1)

if __name__ == "__main__": main()
