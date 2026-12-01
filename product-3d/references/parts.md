# Contents and held things

1. **Measure from photos**, in centimetres, against something of known size: the bottle's width, a printed scale (400 ml between two marks gives a bottle's diameter), the stated capacity.
2. **recipe.json**, by `kind`: `printed_scoop`, `ribbed_scoop`, `softgel`, `open_box` (a box and a stick made as packs, repeated inside), `clear_bottle` (wall profiles outside and inside, thread, lid,
   liner, plug, drink and foam solids, the brand's vector logo wrapped as real shapes, a measuring scale). Every number is in the recipe. Examples: `examples/*/recipe.json` (put your own photo paths in).
3. **Build**: `python scripts/contents.py recipe.json out` then `blender -b -P scripts/blender_parts.py -- out 32`.
4. **Check**: `python scripts/contents_check.py recipe.json out`.
5. **See-through** things take the pale middle's and the edge's colour from the photo (`through`), and are checked over a striped card. `bend` is how far a viewer shifts what is behind a clear wall:
   too much doubles the print on it.
6. Numerals too small to copy are set in a close font and listed under `unseen`. Make a container empty and filled.
