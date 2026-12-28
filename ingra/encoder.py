"""Tokenizer shared by graph hubs and lexical search."""
import re

STOP = set("""a an the of to in on for and or is are be it this that with as by at from if then else
than into its your you we i not no do does can will was were has have had but so such these those
there their they them which who what when where how all any each one two""".split())


def words(text: str) -> list[str]:
    """Word tokens with repeats kept, for BM25 term frequencies."""
    return [t for t in re.findall(r"\w+|[^\w\s]", text.lower()) if t not in STOP and t not in ".,;:!?()[]{}'\"`-"]
