"""The gate: no model is finished until every part's look sheet has been made from THIS model and every question answered in writing. The answers live beside the model as look.json.
Usage: lookgate.py sheets MODEL.glb          makes the sheets and an empty look.json in MODEL's folder/look
       lookgate.py check  MODEL.glb          says what is missing; exit 1 if anything is"""
import hashlib, json, sys
from pathlib import Path
import hunt

ASK = dict(openings="every opening, looked into from above and over each rim: no slits, streaks, wedges, grey patches", under="floor and underside: no dark fans, seams, background colour", corners="every corner, inside and out: none pinched, black or uneven",
           rims="every rim, lip and edge: no jagged step, partial line or doubled edge", joins="every join with another part: no gap, poke-through or flicker", ends="every end (rope, stick, handle, strap): none open, pinched or twisted", repeats="repeated things (first, last, corner, middle): none leaning through, floating",
           prints="every line of print, sticker and seal: none filled-in, smudged, doubled, fattened, mirrored", clear="see-through parts: nothing doubled, jumping or missing behind", metal="metal: streaks follow the brush, no hard wrap line", unseen="back and sides nobody photographed: no smear, seam or colour step")
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()

def sheets(model):
    m = Path(model); d = m.parent / "look"; S = hunt.look(m, d); parts = [s.stem[5:] for s in S]; (d / "look.json").write_text(json.dumps(dict(model_sha256=sha(m), parts={p: {k: None for k in ASK} for p in parts}), indent=1)); return S

def missing(model):
    """What still stops this model: [] means it may go in."""
    m = Path(model); f = m.parent / "look" / "look.json"
    if not f.exists(): return ["nobody has looked at it: no look.json (lookgate.py sheets)"]
    j = json.loads(f.read_text()); r = []
    if j.get("model_sha256") != sha(m): return ["the model changed after it was looked at"]
    if not j.get("parts"): return ["no parts were looked at"]
    for p, q in j["parts"].items():
        if not (m.parent / "look" / f"look_{p}.jpg").exists(): r.append(f"{p}: its sheet is missing")
        for k in ASK:
            a = q.get(k)
            if not isinstance(a, dict) or a.get("ok") not in (True, "none") or len(str(a.get("saw", "")).strip()) < 4: r.append(f"{p}: {k} " + ("found a fault: " + str(a.get("saw")) if isinstance(a, dict) and a.get("ok") is False else "not answered"))
    return r

def answer(model, answers):
    """answers = {part: {question: [True | False | "none", what was seen]}}; "*" answers for every part that has no answer of its own."""
    f = Path(model).parent / "look" / "look.json"; j = json.loads(f.read_text())
    for p, q in j["parts"].items():
        for k in ASK:
            a = answers.get(p, {}).get(k) or answers.get("*", {}).get(k)
            if a: q[k] = dict(ok=a[0], saw=a[1])
    f.write_text(json.dumps(j, indent=1)); return missing(model)

if __name__ == "__main__":
    if sys.argv[1] == "sheets": print("\n".join(map(str, sheets(sys.argv[2]))))
    else: r = missing(sys.argv[2]); print("\n".join(r) or "looked at, nothing missing"); sys.exit(bool(r))
