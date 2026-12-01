---
name: product-3d
description: Turn photos of a real product into a clean, correctly sized 3D model (.glb), and hunt any .glb for artifacts before anyone sees it. Use when someone asks for a 3D model of a product, pack, bottle, pouch, box, tube, scoop, pill or shaker from photos or a shop link; when a product label looks blurry in 3D; or when a 3D model needs checking for holes, gaps, dark slits, flicker, smears or other faults.
---

# Product photos to 3D, with a real artifact hunt

Processor only: no GPU, no paid service, no AI-made pixels. The shape is measured from photos, the print is the real photo redrawn sharp, and nothing unseen is invented.

Needs: Blender (`blender` on the PATH), Python 3.12 with `requirements.txt`, and, for packs and word checks, a Mac (its Vision framework cuts out and reads) with Xcode's command line tools. Scripts are in `scripts/`; run them with the same Python.

## Pick the way in

| The thing | Way | Read first |
|---|---|---|
| Opaque pack with print: bottle, tub, tube, box, pouch, stick | `twin_job.py job.json` | [references/packs.md](references/packs.md) |
| Contents and held things: scoop, softgel, clear bottle or shaker, open box | `contents.py` → `blender_parts.py` → `contents_check.py` | [references/parts.md](references/parts.md) |
| Any model at all, made anywhere | `hunt.py` and `lookgate.py` | [references/hunt.md](references/hunt.md) |

## Always, in this order

1. **Find the biggest official photo.** List every picture on the product's own page with its size. An enlarged small photo is never used while a bigger one exists. Ask before downloading anything else.
2. **Look at the files, then label them.** Never label from search order.
3. **Build one at a time.** Two builds at once starve each other.
4. **Every product gets its contents too**, the same turn: the scoop in the tub, the pill in the bottle, the sticks in the box, the drink in the shaker.
5. **Never wrap a photo on clear plastic.** Use `clear_bottle`, judged over stripes or a printed sheet, never on plain grey.
6. **Hunt** (`references/hunt.md`, every step), then **look**, part by part, and write down what you saw. The gate refuses a model without it.
7. **Show the 3D model, turnable**, not pictures of it. Say what is estimated and what nobody photographed.

## Rules

- **"All checks pass" is not "clean".** Each real fault so far passed every check that existed. Look.
- **A new fault becomes a check first**: add a model broken that way to `tests/broken.py`, show the check failing on it, fix the cause in the builder (not the one model), then rerun every model made so far.
- **Nothing invented**: sides with no photo stay plain and are listed under `unseen`; sizes not given are marked estimated, with how.
- **Never declare a fault away.** A recipe's `"hunt"` block is only for what the real product has: a hanging hole, a ring, cloth edges.
- Report how many places were looked at, every fault found, fixed or not, and what could not be seen.
