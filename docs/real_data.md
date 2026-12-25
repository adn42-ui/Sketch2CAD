# Collecting and labelling real sketches

This guide is for the person who draws and photographs the sketches. No programming is needed: you
run four short commands and use a free CAD program. The photos plus a correct DXF for each sketch
become the **real benchmark**: the test that tells us how well Sketch2CAD works on actual paper,
not on simulated drawings.

## Fast path: draw from a card (about 2 minutes per sketch, no CAD program)

Nobody else is supplying real drawings, so the main way to collect them is to draw parts yourself from
printed cards. The truth DXF is made **before** you draw, from the same part as the card, so you never
correct a DXF by hand.

1. **Print the cards** (once for 30 cards, about 15 minutes to generate):

   ```powershell
   python -m sketch2cad.real_data brief --n 30 --out data/real/briefs
   ```

   This writes `data/real/briefs/b000/` ... `b029/` (each with `card.png`, `truth.dxf`, `brief.json`) and one
   printable `data/real/briefs/briefs_b000-b029.pdf`, one A4 page per card. More later:
   `brief --n 30` again continues after the last card (cards are never overwritten; `--start N` picks a number).
   A card shows a clean reference drawing (solid outline and holes, dashed bend lines) and, on about 3 in 4
   cards, the dimensions to write in blue. The other cards are shape only (draw them without dimensions).
2. **Draw each card by hand, in your own style**: copy it, do not trace it. Draw it as large as the page
   allows. **Vary the pens and the paper on purpose** (pencil light and dark, ballpoint, fineliner, marker;
   plain, graph and lined paper), and ideally draw some with your other hand or let a colleague draw a few.
   Write the dimensions in your own handwriting next to the features.
3. **Photograph** each drawing as in section 2 (all four corners of the page visible, 2-3 photos, different
   light and angle).
4. **Register it**, naming the card it came from:

   ```powershell
   python -m sketch2cad.real_data add C:\Photos\p1.jpg C:\Photos\p2.jpg --id s001 --brief b007 --pen pencil --paper graph
   ```

   The thickness, size and dimension flag come from the card, `truth.dxf` is copied in, the draft is made as
   usual and the truth is checked against your photo at once. Add `--pen` and `--paper` as they were.
5. **Look at `data/real/s001/truth_overlay.jpg`** (that is the only check). If the lines sit on your
   drawing, the status is `labelled` and you are done. If the drawing differs from the card (you drew
   a hole elsewhere, forgot a bend, or the page was not readable), the status is `mismatch` (or stays
   `draft`): fix `truth.dxf` as in section 4 step 2, or retake the photo, then run `validate s001`.

   **When to use `--accept-card`:** the overlay shows the card's part (same outline, same holes, same bends) but
   the automatic check still says `mismatch`, because you drew it freely or the pencil is too faint for the ink to be
   found. Look at `truth_overlay.jpg`, then run `validate s001 --accept-card` (or add it to `add`). The status becomes
   `labelled` (shown as `labelled*` by `list`) and the entry records `accepted_by_user: true` with the reason and the
   automatic fit numbers. **When NOT to:** a feature is missing or added (a hole you forgot, an extra bend, a different
   notch). Then the card is not what you drew: fix `truth.dxf` instead. It only works on sketches registered with
   `--brief`.

Free-form sketches (parts you design and draw yourself, no card) are still valuable: they are the
messier, more varied ones, and the cards only cover the shapes we thought of. Please also draw **some
free-form sketches** (a third of the set is a good aim) and register them with the manual workflow in
section 4.

### The dev/test split (never look at "test" photos to tune)

When a sketch is added it is assigned, once and for all, to `dev` or `test` (a hash of its id; about 1 in 3
is `test`). It is stored as `split` in `index.json` and never changes. The rule:

* **dev** sketches are for development: look at them, tune on them, use them in benchmarks.
* **test** sketches are the real final test. Do not look at their photos, drafts or outputs to tune
  anything (checking a `truth_overlay.jpg` to confirm the label is fine, nothing else). They are scored only at
  a milestone, once, and the result is logged in `docs/EVALUATION_LOG.md`.
* In code, `load_index(root, split="dev")` for everything that tunes. `split="test"` is refused unless
  `final_test=True` is passed (and benchmarks must call `evalset.check_real_split(split, final_test)`, the
  counterpart of `check_seed`). Plain `load_index(root)` returns all entries and is for bookkeeping
  (`list`, `validate`, `stats`) only.

---

**Time per sketch with the manual workflow (about 8 to 10 minutes once you have done two or three):**

| Step | Minutes |
|---|---|
| Draw the sketch (not counted below; draw several in one sitting) | - |
| Take 2-3 photos and copy them to the PC | 1 |
| `add` (runs the converter, about 10-20 s) and look at `draft_check.jpg` | 1 |
| Fix the draft DXF in the CAD program, compare with the sketch | 4-6 (1-2 for a simple rectangle) |
| `validate`, look at `truth_overlay.jpg`, fix anything that is off | 1-2 |
| **Total** | **7-10** |

If one sketch takes much longer than 10 minutes, the sketch is probably too complicated; draw an
easier one instead. Batching (draw 10, photograph 10, label 10) is faster than doing one at a time.

## 1. What to draw

Draw the way you normally sketch a sheet-metal flat pattern by hand: outline, holes, bend lines
(dashed), and dimensions and notes written next to the features. Do **not** draw neatly for the
computer. The point is to test messy, real drawings.

Use the real part sizes you would use (roughly 50 to 400 mm). Pick a sheet thickness for each
sketch and note it (0.8, 1.0, 1.5, 2.0 mm are typical).

**Target: 30 sketches minimum, 60 ideally, ideally drawn by 3 or more people** (each person draws differently, and a model tuned on one hand can fail on another; record who drew each one in `drawn_by`). Aim for roughly this mix (one sketch usually covers
several rows; count it under its main outline):

| Shape | Min of 30 | Ideal of 60 | Notes |
|---|---|---|---|
| Plain rectangle plate, 1-4 holes | 4 | 8 | |
| Rectangle with bends (one or two bend lines) | 4 | 8 | dashed lines across the part |
| L-shape | 4 | 8 | with and without bends |
| T-shape or U-shape | 4 | 8 | |
| Rectangle with notches or tabs on the edges | 4 | 8 | |
| Chamfered or filleted (rounded) corners | 4 | 8 | corner size 5 to 20 mm |
| Slots (obround holes) and rectangular cutouts | 4 | 8 | inside the outline |
| Mixed "real part": outline + holes + slots + 2 bends | 2 | 4 | the hardest, the most useful |

Also vary these on purpose, they matter as much as the shapes:

* **Pen:** pencil (some light, some dark), ballpoint or fineliner (black and blue), thick marker.
* **Paper:** plain white and graph (squared) paper, at least a third of each. A few on lined paper
  if you have it.
* **Dimensions:** about 3 in 4 sketches with written dimensions (e.g. `120`, `R5`, `Ø8`, `2 x 45°`),
  and a few with only the shape, so we can measure both cases. Give a bend note such as "UP 90" on a
  few.
* **People:** if a colleague can draw 10 sketches in their own style, that is worth more than 10 more
  of your own.

## 2. How to photograph

* Use your phone. Any recent phone is fine; if you have two phones, use both across the set.
* Put the sheet on a **plain, darker, uncluttered surface** (a desk, a dark cloth). All four corners of
  the page must be visible, with a small gap of table around the page. Do not cut off any edge.
* Hold the phone above the page, roughly parallel to it, so the whole page fills most of the frame.
  A slight angle is fine and is useful.
* **Take 2 or 3 photos per sketch**, different on purpose:
  1. Straight above, good even light (the "easy" one).
  2. From an angle (about 20 to 30 degrees off straight), or rotated by some degrees.
  3. Different lighting: lamp from the side, or a dim room, or the sheet slightly curled.
* **No flash.** Flash makes a white glare patch that hides lines. Avoid your own shadow or the
  phone's shadow across the drawing; move the lamp.
* Focus by tapping on the drawing before the shot. Check on the phone that the pen lines are sharp
  when you zoom in.
* Leave the photos at the phone's normal size (a normal JPEG; you do not need to shrink them).
  Copy them to the PC by USB, cloud, or e-mail yourself.

## 3. Where things live

Everything real goes under `data/real/` in the project folder. That folder is **ignored by git**: the
photos stay on your PC. The program creates it for you.

```
data/real/
  index.json               list of all sketches (managed by the tool)
  s001/
    photo_1.jpg  photo_2.jpg  photo_3.jpg    your photos
    draft.dxf                what the converter made (a starting point)
    draft_check.jpg          the draft drawn over your photo
    truth.dxf                YOU create this: the corrected, true part
    truth_overlay.jpg        the truth drawn over your photo, to check by eye
    draft_meta.json          bookkeeping, ignore
  s002/ ...
```

Pick short ids: `s001`, `s002`, ... (letters, digits, `-` and `_` only).

## 4. Labelling workflow (the 7-to-10 minute part)

All commands run in a terminal in the project folder, with the project's Python. The examples use
`python`; on this PC that is `.venv\Scripts\python` (or activate the venv first with
`.venv\Scripts\Activate.ps1`).

### Step 1: make a draft

```powershell
python -m sketch2cad.real_data add C:\Photos\bracket_1.jpg C:\Photos\bracket_2.jpg --id s001 --width-mm 157.5 --height-mm 94.5 --thickness 1.5 --pen pencil --paper graph --notes "L bracket, 2 bends"
```

What this does: copies the photos into `data/real/s001/` (as `photo_1.jpg`, `photo_2.jpg`, ...), runs the
normal converter on the first photo that works, writes `draft.dxf` and `draft_check.jpg`, and adds
the sketch to `index.json` with status `draft`.

Options:

| Option | Meaning |
|---|---|
| `--id` | required, your short name |
| `--width-mm`, `--height-mm` | the true overall size of the outline, from your dimensions. Give both if you can: the draft then has the right scale |
| `--thickness` | sheet thickness in mm (default 1.0). Written into the DXF and the index |
| `--pen` | `pencil`, `pen`, `marker` or `other` (default `pen`) |
| `--paper` | `plain`, `graph`, `lined` or `other` (default `plain`) |
| `--no-dimensions` | add this if the sketch has no written dimensions |
| `--notes` | free text, e.g. "faint pencil, shadow on the right" |
| `--drawn-by` | free text, who drew it (optional) |
| `--brief bNNN` | the printed card this was drawn from: copies its truth, takes thickness / size / dimensions from it and validates at once (see the fast path) |
| `--briefs-dir` | where the cards are (default `data/real/briefs`) |

The converter prints some warnings. Ignore them; they are why you check the draft.
Open `draft_check.jpg`: the draft is drawn in red (cut) and green (bend) over your page. It shows how
good or bad the draft is. If no draft could be made (page not found), the photos are still saved; retake
the photo with all four corners visible, or draw the part from scratch in step 2.

### Step 2: correct the DXF to the true part

Open `data/real/s001/draft.dxf` in a free CAD program and make it match **what you meant to draw** (use
your written dimensions, not the exact lengths of the wobbly lines). Save the result as
**`data/real/s001/truth.dxf`** in the same folder (File > Save As; do not overwrite `draft.dxf`, keep it
for comparison).

Free programs that work: **LibreCAD** (easiest for 2D), **QCAD Community Edition**, and **FreeCAD**
(Draft workbench; File > Export as DXF). Any CAD program that writes DXF works.

**Layers: the layer name is what gives a line its meaning.** Keep exactly these names:

| Layer | What goes on it | Looks like |
|---|---|---|
| `CUT` | The outer outline, inner cutouts (slots, rectangles), and holes (circles). Draw continuous lines, arcs and full circles | solid |
| `BEND_UP` | Bend lines that fold **toward you** (the viewer) | dashed, green |
| `BEND_DOWN` | Bend lines that fold **away** from you | dashed, red |
| `BEND_NOTES` | A text next to each bend line, see below | text |

Anything on other layers (e.g. a `DIMENSIONS` layer) is ignored; that is fine.

**What to check and fix, in order:**

1. **Outline:** one closed loop on `CUT`. Corners that should be sharp are sharp; chamfers and fillets
   are lines and arcs (a fillet is a real arc, not a polyline of tiny segments). No gaps: the end of
   each line must touch the next one. In LibreCAD, `Snap to endpoints` on makes this easy.
2. **Size:** every dimension equals what you wrote on the sketch. Check overall width and height first.
   If the sketch has no dimensions, make the sizes sensible round numbers.
3. **Holes and slots:** holes are circles on `CUT` with the right diameter and position. A slot is a
   closed shape on `CUT` (two lines and two half-circle arcs), or if you prefer a drawn slot, a
   rounded rectangle. Rectangular cutouts are closed four-sided loops on `CUT`. All of these must lie
   entirely inside the outline and not touch it or each other.
4. **Missing or extra features:** delete things the converter invented, add what it missed.
5. **Bends:** each bend is a straight line from edge to edge of the outline (or across a cutout), on
   `BEND_UP` or `BEND_DOWN`. Wrong layer = wrong direction: move it to the other layer (select the line
   > change its layer in the Layer / Properties panel).

**Bend notes.** Put a text (TEXT or MTEXT) on layer `BEND_NOTES`, within about 15 mm of the bend
line (or half its length, whichever is larger), reading

```
UP 90° R1.5
```

that is: direction (`UP` or `DN`/`DOWN`), angle in degrees, and `R` followed by the inner bend radius in
mm. Variants such as `UP 90 R1.5` and `DN 90 R2` are accepted too. If a bend has no note, the tool
assumes 90 degrees and a radius equal to the sheet thickness and warns about it. The note's direction
word is only a label; the layer (`BEND_UP`/`BEND_DOWN`) decides the direction. Use what the sketch says
(e.g. "BEND 90° UP"); if the sketch does not say, use 90° and radius = thickness.

**Units and thickness:** draw in millimetres. If the file has a "units" setting, set it to millimetres.
The sheet thickness is stored in the file header by the converter; some CAD programs drop it when
saving. That is not a problem: the tool then uses the thickness from `index.json` and says so.

**Do not** use splines or ellipses (they cannot be read), and do not leave the part in a block that
you moved far away; plain lines, arcs and circles are best. Save as DXF **R2010 or newer, ASCII**
(LibreCAD: "Drawing Exchange DXF 2010 (*.dxf)").

### Step 3: validate

```powershell
python -m sketch2cad.real_data validate s001
```

This reads `truth.dxf`, checks that it is a valid flat pattern (closed outline, holes and cutouts
inside the outline, bends inside the part, no overlaps), prints the dimensions and the feature
counts (holes, cutouts, bends, arcs) and any warnings, writes `truth_overlay.jpg`, and, if all is
well, sets the status to `labelled`.

If something is wrong, it prints `error:` with what to fix (e.g. "cannot be read as a flat pattern",
"no closed outline found on the CUT layer") and the status stays `draft`.

**Look at `truth_overlay.jpg`.** The truth is drawn in red (cut) and green (bend) on top of your
rectified photo, scaled and placed automatically to the best fit (no need to match anything exactly
by hand). Your drawing's lines should run along the red lines. A shape that is clearly off
(a missing slot, a hole in the wrong spot, an edge too long) means the truth has a mistake: fix
`truth.dxf` and run `validate` again. The title shows a "fit" figure (median gap in mm, and the share of
the outline that sits on ink); a low share (below about 50 %) also produces a warning. The overlay is a
rough check for your eyes, not an exact measurement: hand-drawn lines are wobbly by a millimetre or two.

When you are satisfied that the overlay agrees with the sketch, you may mark it as done:

```powershell
python -m sketch2cad.real_data validate s001 --verified
```

Status meanings: `draft` (photos added, truth not yet valid), `labelled` (truth.dxf valid), `verified`
(you looked at the overlay and it is right). Re-running `validate` never lowers `verified`.

### Step 4: repeat, and check progress

```powershell
python -m sketch2cad.real_data list
python -m sketch2cad.real_data stats
```

`list` prints a table of all sketches and their status. `stats` counts sketches by status, pen, paper,
with/without dimensions, shape family (rectangle, rounded rectangle, chamfered rectangle, L-shape,
notched / T / U, complex) and by features (holes, cutouts, bends). Use it to see what you still need
(e.g. "no marker sketches yet"). `validate` with no id checks every sketch that has a `truth.dxf`.

## 5. Privacy

* The photos are **your private data**. They stay on your PC, in `data/real/`.
* `data/real/` is listed in `.gitignore`, so git ignores it, with one exception: the placeholder
  `data/real/README.md`. Before every `git add`, `git commit` or `git push`, run `git status` and make
  sure no `.jpg`, `.dxf` or `index.json` from `data/real/` appears in the list. Never use
  `git add -f` on that folder.
* Do not draw anything confidential (a customer's real part with their name or drawing number). Use
  made-up parts, or remove labels. Check backgrounds for names, screens, or papers on the desk.
* If you ever want to share the data, ask first: this guide does not authorise publishing the photos.

## 6. Technical reference

### index.json

`data/real/index.json` is a JSON list; each entry is one sketch. Paths are relative to `data/real/`.

```json
[
  {
    "id": "s001",
    "photos": ["s001/photo_1.jpg", "s001/photo_2.jpg"],
    "truth": "s001/truth.dxf",
    "thickness": 1.5,
    "drawn_by": "me",
    "pen": "pencil",
    "paper": "graph",
    "has_dimensions": true,
    "notes": "L bracket, 2 bends",
    "status": "draft",
    "brief": "b007",
    "split": "dev"
  }
]
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `id` | string | yes | unique; letters, digits, `-`, `_`; also the folder name |
| `photos` | list of strings | yes | at least one path |
| `truth` | string | yes | path of the ground-truth DXF (may not exist while `draft`) |
| `thickness` | number > 0 | yes | sheet thickness, mm |
| `drawn_by` | string or null | no | free text |
| `pen` | `pencil`, `pen`, `marker`, `other` | yes | |
| `paper` | `plain`, `graph`, `lined`, `other` | yes | |
| `has_dimensions` | true or false | yes | dimensions/notes written on the sketch |
| `notes` | string | yes | free text, may be empty |
| `status` | `draft`, `labelled`, `verified`, `mismatch` | yes | see above; `mismatch` = drawn differently from its card, fix `truth.dxf` |
| `brief` | string or null | no | id of the card it was drawn from |
| `accepted_by_user` | true or false | no | `--accept-card`: a person confirmed it is the card's part despite the automatic fit |
| `accept_reason` | string or null | no | what was accepted, with the automatic fit gap and on-ink share |
| `split` | `dev` or `test` | no (added on load if missing) | fixed at registration; see the split rule at the top |

Any other field, a missing field, a wrong type or a duplicate id is reported with the entry and
field name when the index is loaded. For code (e.g. the benchmark) use `sketch2cad.real_data`:

```python
from sketch2cad.real_data import load_index, load_truth
for e in load_index("data/real", split="dev"):   # "test" needs final_test=True
    if e.status in ("labelled", "verified"):
        pattern = load_truth(e, "data/real")   # a FlatPattern, units mm
```

### How the overlay is aligned

For sketches drawn from a card (`--brief`) the fit does not trust the draft: spiral binding, punched holes and
border components are removed from the ink, then all four right-angle rotations and part sizes from 30 to 98 % of the
page are scanned over every position, and the best few are refined (the draft's own guess is one more start). The card says "copy roughly", so the check is "same part", not "same proportions": after the similarity search a bounded
affine refinement runs (separate x and y scale with the aspect change limited to 0.80-1.25, shear limited to
+-0.10, rotation free). The mismatch test and the overlay use this fit, and the fitted aspect change and shear are
written in the overlay caption, in `validate`'s report and in the entry's `notes` (`[card fit: aspect x0.93, shear
+0.02]`). The thresholds are unchanged (at least 60 % of the outline on ink, median gap at most max(3 mm, 3 % of the
longer side)). A different part, or a drawing that needs more stretch than the limits, is still `mismatch`; fix
`truth.dxf` to what you drew. Sketches without a card keep the plain similarity fit.

**For the real benchmark (WP16):** card sketches *with* dimensions are scored against the card's true millimetres (the
solver should recover them from the written values, so the drawing's own proportions do not matter). Shape-only card
sketches have no written size to recover, so they are scored on topology, feature counts and affine-aligned
positions, not on absolute size. Within a dimensioned card sketch, a feature constrained by a written dimension is
scored in the card's true mm; a feature with no written dimension (for example the bend positions on b009) is scored
by its affine-aligned relative position with a tolerance of 5 % of the part's longer side (proposed), because nothing
on the paper fixes it.

The photo is flattened with the normal page detection (the page corners become a rectangle). The
DXF has no idea where it sits on that page, so a similarity transform (one scale, a rotation and a
shift; never a mirror) from DXF millimetres to page pixels is fitted: the transform that puts the
DXF's outline closest to the dark ink and the ink closest to the DXF. It is a similarity only, so a
wrong dimension is not "absorbed" but shows as a mismatch.

## 7. A worked example

You photographed a sketch of an L-shaped bracket, 157.5 x 94.5 mm, 1.5 mm sheet, drawn in pencil on
graph paper, with two bends. Photos: `C:\Photos\bracket_1.jpg` (straight on) and `bracket_2.jpg`
(angled).

```powershell
cd C:\Users\you\Documents\Sketch2CAD
.venv\Scripts\Activate.ps1

# 1. Draft
python -m sketch2cad.real_data add C:\Photos\bracket_1.jpg C:\Photos\bracket_2.jpg --id s001 --width-mm 157.5 --height-mm 94.5 --thickness 1.5 --pen pencil --paper graph --notes "L bracket, 2 bends"
```

Output (warnings, then):

```
Added 's001' (2 photo(s)).
Next: check data\real\s001\draft_check.jpg, correct data\real\s001\draft.dxf in a CAD program and save it as data\real\s001\truth.dxf, then run: validate s001
```

Open `data\real\s001\draft_check.jpg`. Suppose the draft came out as a plain rectangle, with the holes,
slots and bends missing (it happens). Then:

2. Open `data\real\s001\draft.dxf` in LibreCAD. Delete the outline; draw the L outline on layer `CUT`
   from your dimensions, add the four holes and slots on `CUT`, the two bend lines on `BEND_UP`, and
   a text `UP 90° R1.5` on `BEND_NOTES` next to each bend. File > Save As `data\real\s001\truth.dxf`.
   (If the draft had been right, you would just copy it:
   `copy data\real\s001\draft.dxf data\real\s001\truth.dxf`.)

```powershell
# 3. Validate
python -m sketch2cad.real_data validate s001
```

```
s001: OK
  L-shape, 157.5 x 94.5 mm, thickness 1.5 mm
  holes 4, cutouts 4, bends 2, boundary arcs 2
  overlay fit: median gap 0.0 mm, 100% of outline on ink (see truth_overlay.jpg)
1/1 validated.
```

Open `data\real\s001\truth_overlay.jpg`: the red outline should follow your pencil lines. It does,
so:

```powershell
python -m sketch2cad.real_data validate s001 --verified
python -m sketch2cad.real_data list
python -m sketch2cad.real_data stats
```

```
id    status    photos  pen     paper  dims  t(mm)  drawn_by
s001  verified  2       pencil  graph  yes   1.5
```

`stats` shows the counts by shape, pen and paper; keep going until you have your 30 to 60. When you
are done, tell whoever runs the benchmark (WP16) that `data/real/` is ready.

### Common problems

| Message or symptom | What to do |
|---|---|
| `page not found` / "No draft DXF could be made" | The photo's page edges are not visible. Retake: all four corners, darker plain table, no glare. The photos are kept; you can still draw `truth.dxf` from scratch |
| `truth.dxf does not exist yet` (error) | Save your corrected DXF in the sketch's folder under exactly that name |
| `... cannot be read as a flat pattern` | Save as DXF R2010+ (ASCII), not DWG or "DXF binary"; check it opens again |
| `no closed outline found on the CUT layer` / a warning about an open chain | A gap between two lines on `CUT`, or the outline is on another layer. Zoom in to the corners and snap the endpoints together |
| warning `circle ... lies outside the boundary and was dropped` / `closed loop ... lies outside` | A hole or cutout is not inside the outline (or the outline is not the biggest closed shape) |
| `no thickness stored` | A CAD program dropped it. The tool used the thickness from `index.json`; nothing to do |
| warning `has no BEND_NOTES text` | Add a text on `BEND_NOTES` near the bend, like `UP 90° R1.5` |
| overlay fit below 50 % | Open `truth_overlay.jpg`. A feature is wrong or missing, or the DXF outline differs from the drawing |
| `id ... is already in the index` | Choose another id, or delete that folder and its entry from `index.json` by hand |
