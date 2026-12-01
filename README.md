# product-3d

A Claude Code skill that turns photos of a product into a clean, correctly sized 3D model (`.glb`), and hunts any model for artifacts before anyone sees it.

No GPU, no paid service, no AI-made pixels. The shape is measured from photos, the print is the real photo redrawn sharp, and what nobody photographed stays plain and is listed.

![Example models](examples/all.jpg)

## Install

```bash
git clone https://github.com/maxwelldalrymple/product-3d-skill
cp -R product-3d-skill/product-3d ~/.claude/skills/product-3d
pip install -r product-3d-skill/product-3d/requirements.txt
```

You also need [Blender](https://www.blender.org) with `blender` on your PATH. Packs and the checks that read words need a Mac with Xcode's command line tools (`cutout.swift` and `ocr.swift` use its Vision framework). The artifact hunt runs anywhere Blender does.

Then ask Claude: *"make a 3D model of this product"* with a link or photos, or *"hunt this .glb for artifacts"*.

## The artifact hunt

A hole in one wall shows the far wall behind it, so pictures from outside miss it. The hunt reads the model itself.

**Holes, seven ways:** open edges, faces or pieces turned inside out, tunnels the product doesn't have, 60,000 sight lines that must never see the inside first, see-through texture, air leaking in through a narrow gap, and 47 pictures.

**Everything else:** black slits from wrong lighting, streaky shading on flat faces, needle kinks, flicker (z-fighting) between parts and within one, crumbs, floating parts, colour steps at texture joins, smeared print, mirrored print, print doubled by clear plastic.

Every check has a model broken that way on purpose, and good models that must stay quiet:

![Broken on purpose](examples/faults/broken_on_purpose.jpg)

```bash
python product-3d/scripts/hunt.py model.glb out                # exit 1 and a list if anything is found
python product-3d/scripts/hunt.py model.glb out recipe.json    # with what the real product has (a hanging hole, a ring)
python product-3d/scripts/lookgate.py sheets model.glb # every part alone, from all round, above, below and inside
python product-3d/scripts/lookgate.py check model.glb  # refuses until every question is answered for every part
```

Then a person, or Claude, looks: [references/hunt.md](product-3d/references/hunt.md) says where, and for what. On the models below the look still found faults that every check had passed.

## Crisp print

Enlarging a small label photo keeps its soft edges. `crisp.py` works out how much ink covers each spot, redraws each edge once where the photo has it, and makes white ink one white. No font is guessed. It can't add detail the photo never had, so small type from a small photo stays lumpy.

![Before and after](examples/faults/crisp_before_after.jpg)

## Examples

Each folder has the finished model, its recipe, what the checks said, and the written answers from the look. Their source photos aren't included: `about.json` links the page each was made from, and `YOUR/…` in a recipe marks where your own file goes. Sizes are estimated, and `about.json` says how.

| Model | Way | Checks | Parts looked at | Size | |
|---|---|---|---|---|---|
| [AG1 Next Gen pouch](examples/pouch) | pack | 13/13 | 1 | 11.1 MB | [job](examples/pouch/job.json) · [views](examples/pouch/views.jpg) · [look](examples/pouch/look.json) |
| [AG Omega3 bottle](examples/omega3-bottle) | pack | 13/13 | 1 | 12.4 MB | [job](examples/omega3-bottle/job.json) · [views](examples/omega3-bottle/views.jpg) · [look](examples/omega3-bottle/look.json) |
| [AG1 Creatine tub](examples/creatine-tub) | pack | 13/13 | 1 | 12.7 MB | [job](examples/creatine-tub/job.json) · [views](examples/creatine-tub/views.jpg) · [look](examples/creatine-tub/look.json) |
| [AGZ box](examples/agz-box) | pack | 13/13 | 1 | 17.5 MB | [job](examples/agz-box/job.json) · [views](examples/agz-box/views.jpg) · [look](examples/agz-box/look.json) |
| [AGZ stick pack](examples/agz-stick) | pack | 15/15 | 1 | 13.8 MB | [job](examples/agz-stick/job.json) · [views](examples/agz-stick/views.jpg) · [look](examples/agz-stick/look.json) |
| [AGZ open box, 30 sticks](examples/agz-open-box) | parts | 6/6 | 2 | 29.8 MB | [recipe](examples/agz-open-box/recipe.json) · [views](examples/agz-open-box/views.jpg) · [look](examples/agz-open-box/look.json) |
| [Omega3 softgel](examples/softgel) | parts | 7/7 | 1 | 1.3 MB | [recipe](examples/softgel/recipe.json) · [views](examples/softgel/views.jpg) · [look](examples/softgel/look.json) |
| [AG1 scoop](examples/printed-scoop) | parts | 6/6 | 2 | 1.0 MB | [recipe](examples/printed-scoop/recipe.json) · [views](examples/printed-scoop/views.jpg) · [look](examples/printed-scoop/look.json) |
| [Creatine scoop](examples/ribbed-scoop) | parts | 4/4 | 5 | 0.8 MB | [recipe](examples/ribbed-scoop/recipe.json) · [views](examples/ribbed-scoop/views.jpg) · [look](examples/ribbed-scoop/look.json) |
| [AG1 Shaker](examples/shaker) | parts | 7/7 | 7 | 11.6 MB | [recipe](examples/shaker/recipe.json) · [views](examples/shaker/views.jpg) · [look](examples/shaker/look.json) |
| [AG1 Shaker, filled](examples/shaker-filled) | parts | 6/6 | 9 | 13.9 MB | [recipe](examples/shaker-filled/recipe.json) · [views](examples/shaker-filled/views.jpg) · [look](examples/shaker-filled/look.json) |

Product names and label designs belong to AG1. This project isn't affiliated with or endorsed by them.

## Tests

```bash
python -m pytest product-3d/tests -q
```

`test_broken.py` needs Blender; `test_twin.py` builds whole packs, so it needs a Mac and takes a while.

## What it doesn't do

- Pinched corners, odd repeats and filled-in letters are judged by eye, not by a check.
- The leak test can't see gaps narrower than about 1.5 mm on large models.
- Writing a recipe for a new kind of part is still work: Claude measures it from the photos.

MIT licence for the code.
