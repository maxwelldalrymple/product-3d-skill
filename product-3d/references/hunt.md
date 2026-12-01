# The artifact hunt

Every model, every version, before anyone sees it. A model is not "ready" until every step below is done and written down. "All checks pass" is never enough on its own:
each time a person has found a fault, every check was green.

## A. What the machine hunts (`hunt.py`, part of every pack and parts check; one spot fails the model)
**Holes, seven ways.** Daylight through both walls is the only hole a picture shows; a hole in one wall shows the far wall behind it and passes.
1. **Open edges**: any edge of a solid with a face on one side only (a pinhole, a missing floor, a split seam).
2. **Turned faces**: faces or whole pieces inside out, each letter on its own.
3. **Tunnels**: holes right through a solid that the real product doesn't have. Real ones (a hanging hole, a ring) are counted in the recipe, and a missing one fails too.
4. **Sight lines**: 60,000 from all round; seeing the inside of a solid first means a hole.
5. **See-through pixels** in a texture. 6. **Air leaks**: air reaching inside only by a narrow gap between parts (a lid not down). 7. **47 pictures**, above and below, as before.
**The rest.** Wrong lighting (black slits), streaky shading on flat faces, a band of print colour round plain sides, needle kinks and folded skin, flicker between parts and within one, crumbs, parts that float, a colour step at a texture join, smeared print,
mirrored print, print doubled by thick clear plastic, jagged edges, soft or uneven print, smudges or lost print from sharpening, poke-through.

Each one has a **model broken that way on purpose** (`tests/broken.py`, 20 of them) that its check must catch, and good models that must stay quiet (`tests/test_broken.py`). What a product really has
is declared in its recipe under `"hunt"` (`sheets`, `tunnels`, `alpha`, `pocket`, `limits`), with the reason in `unseen` or beside it. Never declare a fault away to make a check pass.

## B. What you hunt by eye: make the sheets (`lookgate.py sheets MODEL.glb`). **The gate:** `lookgate.py check` refuses a model until every question is answered for every part, with what was seen, for this exact file
One sheet per part: that part ALONE, shaded, from all round, above, below, straight down inside and from over each rim. **Contents hide the inside of a box, a lid hides a neck, a label hides
a wall: so every part is looked at with the others hidden.** Open every sheet at full size and answer each line, yes or no, in writing:

| Look at | Look for |
|---|---|
| Every **opening**: look in from straight above and over each of its four rims | slits, streaks, wedges, grey patches on the floor and walls; the board's thickness the same all round; the print of the outside showing inside |
| Every **floor and underside** | dark fans or spokes from a centre or corner; a seam; the photo's background colour |
| Every **corner** (each one, inside and out) | pinched, stretched or black corners; a corner that turns rounded on one side and sharp on the other |
| Every **rim, lip and edge** | jagged steps, a bright or dark line that runs only part of the way round, two edges a hair apart |
| Every **join** between two parts | a gap you can see through, one part poking through the other, flicker when the view moves a little |
| Every **end** (rope, tube, stick, handle, strap) | open, pinched, twisted, or a different colour |
| **Each repeated thing** (30 sticks, ribs, threads): the first, the last, the corner ones, one in the middle | leaning through its neighbour or the wall, floating, all identical where real ones vary |
| Every **line of print**, sticker, seal, logo | filled-in corners, smudges, doubled letters, fattened small type, colour that isn't the photo's, mirrored text |
| **See-through** parts | print doubled on the near side; things behind vanish or jump; the far wall missing |
| **Metal** | streaks that don't follow the brush, a hard line where the texture wraps |
| The **back and sides nobody photographed** | smeared print, a seam down the middle, a colour step where front meets side |

## C. In the 3D viewer, turning it by hand (people judge here, so hunt here last)
1. The seven buttons (Front … Underneath), then **Spin** one full turn: watch the outline and every line for pops and flicker.
2. **Zoom in until one thumb's width fills the screen** and go round these, stopping at each: top edge, every corner, every join, each line of print, bottom edge, underneath.
3. **Over each rim, looking down inside**, then straight down, then from below looking up.
4. At each stop, **nudge the view left, right, up, down**: slits and flicker only show at some angles .
5. Again from **a very low angle** (light skims the surface and shows dents, steps and seams) and **from far away** (moire, shimmering print).
6. Compare with the photo at the same angle: shape, colour, shine.

## D. Write it down
In `look/look.json` beside the model (`lookgate.answer`): yes, a fault, or "none" (the part has no such thing), and what was seen. An empty answer, a fault, or a model changed since is refused. In the report: how many places were looked at, every fault found (fixed or not), and what could not be seen (`unseen`). Never "clean" without the list.

## E. When a fault gets through
1. Find out **why** it shows (wrong lighting, hole, overlap, texture), from the model itself, not a guess from the picture.
2. Add the broken model to `tests/broken.py`, make it a check, **show the check failing on the faulty model**, then run it on **every** model already made: one box's slits turned out to be on a pouch, a stick and a scoop too.
3. Fix the cause in the builder, not the one model. Rebuild every model that fails, as a new version.
4. Add the place and the look of it to the table above.
