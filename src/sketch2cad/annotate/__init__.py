"""Reading drafting annotations: single-character recognition (WP9), parsing and association (WP10).

``recognise`` (character CNN), ``parse`` (probabilities -> kind + value with context and doubt),
``textread`` (WP8 word boxes -> characters -> parsed lines), ``associate`` (parsed text -> the feature it
dimensions), ``bench_annotate`` (synthetic three-level benchmark).
"""

from .associate import ReadAnnotation, associate
from .parse import ParsedText, parse_probs, parse_string
from .recognise import CHARSET, REJECT, CharRecogniser, group_crops, jitter_polygon

__all__ = ["CHARSET", "REJECT", "CharRecogniser", "group_crops", "jitter_polygon", "ParsedText", "parse_probs",
           "parse_string", "ReadAnnotation", "associate"]
