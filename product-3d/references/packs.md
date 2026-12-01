# A pack from its front photo (bottle, tub, tube, box, pouch, stick)

1. **Photo.** Shop pages often carry see-through PNGs up to 4800 px; the gallery may load lazily, so read the addresses from the page. A bigger photo with a background can be laid over a smaller
   see-through one (same photo: SIFT + homography) to keep its clean outline. Leave out other designs of the same product.
2. **Cut out** by the picture's own transparency (solid parts only, so the shadow drops). Crop away anything that isn't the pack. Put it on magenta, a colour no product is. Paint nothing in.
3. **job.json**: `src` (folder of pictures), `out`, and optionally `link` (a public page or picture to fetch), `shape` (auto, round, tube, box, pouch, stick), `height_cm` + `size_how`,
   `depth_ratio` + `depth_how` (box or pouch, measured from an angled photo), `lid` (share of the height, for a ribbed lid), `rim` (lower when side text shows at the photo's edge),
   `label_text` (only where the reader misreads the photo itself). Examples: `examples/*/job.json`.
4. **Build**: `python scripts/twin_job.py job.json` → `model.glb`, `twin.json` (what was read, measured, chosen and checked), `checks/`.
5. **Crisp print** (`crisp.py`, automatic): how much ink covers each spot is worked out, each edge is redrawn once where half is covered, white ink is one white, rows are steadied so letters can't
   wobble. No font is guessed. It can't add detail a small photo never had: if tiny lines stay lumpy, find a bigger photo.
6. The back and sides stay plain unless photographed. A facts panel alone is not a back.
