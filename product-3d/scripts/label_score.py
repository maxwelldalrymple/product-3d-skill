"""How much of a product's label can be read in a picture. Compares the text read (Vision) with the words on the label.
Usage: label_score.py LABEL.txt OCR.jsonl   (OCR.jsonl = output of `ocr`). Prints one line per picture."""
import difflib, json, re, sys
from collections import Counter
from pathlib import Path

def words(s): return [w for w in re.findall(r"[^\W_]+", s.lower()) if len(w) >= 2]

def score(label, found):
    """Share of the label's words that were read (a word counts when at least 80% of its letters match)."""
    pool = Counter(words(found)); hit = []; miss = []
    for w in words(label):
        m = w if pool[w] > 0 else next(iter(difflib.get_close_matches(w, [x for x in pool if pool[x] > 0], 1, 0.8)), None) if len(w) > 3 else None
        if m: pool[m] -= 1; hit.append(w)
        else: miss.append(w)
    n = len(hit) + len(miss)
    return (len(hit) / n if n else 0.0), miss

if __name__ == "__main__":
    label = Path(sys.argv[1]).read_text()
    for line in Path(sys.argv[2]).read_text().splitlines():
        r = json.loads(line); s, miss = score(label, "\n".join(l["text"] for l in r["lines"]))
        print(f"{Path(r['file']).name:28s} {100 * s:5.1f}%  missed: {' '.join(miss[:14])}")
