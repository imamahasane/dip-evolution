"""Export the speaker notes of the presentation to a Markdown script.

GitHub cannot show PowerPoint speaker notes, so this writes them to
presentation/SCRIPT.md, one section per slide, exactly as they appear in the deck.
Run it again whenever the notes in the deck change.

    pip install python-pptx              # or: pip install -r requirements-dev.txt
    python scripts/export_speaker_notes.py
    python scripts/export_speaker_notes.py --deck other.pptx --out other.md
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "presentation" / "The_Evolution_of_Digital_Image_Processing.pptx"
OUT = ROOT / "presentation" / "SCRIPT.md"
WORDS_PER_MINUTE = 140  # a typical pace for a technical talk


def slide_title(slide) -> str:
    """The slide's title placeholder, or its first line of text if it has none."""
    if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
        text = slide.shapes.title.text_frame.text
    else:
        text = next((s.text_frame.text for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip()), "")
    return re.sub(r"\s+", " ", text).strip() or "(untitled)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deck", type=Path, default=DECK, help="input .pptx (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=OUT, help="output .md (default: %(default)s)")
    a = ap.parse_args()
    try:
        from pptx import Presentation
    except ImportError:
        sys.exit("python-pptx is not installed. Run:  pip install python-pptx")
    if not a.deck.exists():
        sys.exit(f"{a.deck} not found")

    deck = Presentation(str(a.deck))
    sections, words = [], 0
    for n, slide in enumerate(deck.slides, 1):
        notes = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
        words += len(notes.split())
        sections.append(f"## Slide {n} · {slide_title(slide)}\n\n{notes or '*(no speaker notes)*'}\n")

    minutes = words / WORDS_PER_MINUTE
    header = (
        "# Speaker script\n\n"
        f"Speaker notes of [`{a.deck.name}`]({a.deck.name}), exported slide by slide with "
        "`scripts/export_speaker_notes.py`. Edit the notes in the deck, not here, and export again.\n\n"
        f"{len(deck.slides)} slides · {words:,} words · about {minutes:.0f} minutes if read in full at "
        f"{WORDS_PER_MINUTE} words per minute. \"Click\" marks an animation step on the slide.\n"
    )
    a.out.write_text(header + "\n" + "\n".join(sections), encoding="utf-8")
    print(f"Wrote {a.out} ({len(deck.slides)} slides, {words:,} words, ~{minutes:.0f} min)")


if __name__ == "__main__":
    main()
