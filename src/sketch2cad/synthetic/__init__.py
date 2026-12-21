"""Generate random, manufacturable sheet-metal flat patterns.

Each sample is written as four files sharing one name:

* ``<name>.png``          clean black-on-white drawing
* ``<name>.dxf``          the same geometry as CAD
* ``<name>.json``         ground truth (see docs/ground_truth_format.md)
* ``<name>.render.json``  how mm map to pixels in the PNG

Command line::

    python -m sketch2cad.synthetic --n 100 --out data/synthetic/clean --seed 0
    python -m sketch2cad.synthetic --shapes varied --n 100 --out data/synthetic/varied

Placement follows common sheet-metal design rules of thumb, so the patterns
look like parts a shop would actually make:

* hole/slot edge to part edge   >= max(2 t, 2 mm)
* hole/slot edge to bend line   >= 2.5 t + bend radius
* hole/slot edge to each other  >= max(2 t, 2 mm)

where t is the sheet thickness.

Package layout: ``config`` (GeneratorConfig), ``outlines`` (L/T/U/notch/tab
outlines and corner treatments), ``features`` (slot and rectangle cutouts),
``layout`` (clearance bookkeeping), ``generator`` (generate_pattern), ``dataset``
(save_sample, generate_dataset, the CLI).
"""

from .config import CORNER_STYLES, OUTLINE_FAMILIES, GeneratorConfig
from .dataset import GENERATOR_NAME, GENERATOR_VERSION, generate_dataset, main, save_sample
from .features import obround_slot, rounded_rect
from .generator import generate_pattern
from .layout import Rect, _Layout, _overlaps, _snap

__all__ = [
    "CORNER_STYLES", "GENERATOR_NAME", "GENERATOR_VERSION", "GeneratorConfig", "OUTLINE_FAMILIES",
    "Rect", "generate_dataset", "generate_pattern", "main", "obround_slot", "rounded_rect", "save_sample",
]
