"""
baseline.py  ── Feel the problem before you fix it
============================================================
Goal of THIS file: measure how bad things are with NO tokenizer at all.
 
We pretend the "cost" of a language is simply its raw UTF-8 bytes per word. This is
the worst case — every byte counts. It gives us a terrible baseline score, and more
importantly it shows us WHERE the gap comes from, so that everything we build after
this has a clear enemy: shrink that gap.
 
Prerequisite: run fetch.py first so data/en.txt, hi.txt, te.txt, bh.txt exist.
 
Run it:
    uv run baseline.py
"""

from pathlib import Path
 
LANGS = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
    "bh": "Bhojpuri",
}




def load(lang: str) -> str:
    """Read one language's India page that Phase 1 saved."""
    path = Path(__file__).resolve().parent.parent / "data" / f"{lang}.txt"
    if not path.exists():
        raise SystemExit(f"Missing {path} — run `uv run fetch.py` first.")
    return path.read_text(encoding="utf-8")

# --------------------------------------------------------------------------------------
# PART A — WHY the gap exists, shown at the character level
# --------------------------------------------------------------------------------------
# Before measuring whole pages, let's stare at a single word in each script.
# A "character" and a "byte" are NOT the same thing:
#   - Latin letters (a-z) are 1 byte each in UTF-8.
#   - Devanagari and Telugu characters are 3 bytes each in UTF-8.
# So the same number of *characters* costs 3x as many *bytes* in Indic scripts.
# --------------------------------------------------------------------------------------

def show_why():
    samples = [
        ("English",  "India"),      # 5 Latin chars
        ("Hindi",    "भारत"),        # Devanagari
        ("Telugu",   "భారత"),        # Telugu
        ("Bhojpuri", "भारत"),        # Devanagari (same as Hindi)
    ]
    print("PART A · why Indic text is 'expensive' (one sample word each)")
    print(f"  {'language':<10} {'word':<8} {'chars':>6} {'bytes':>6} {'bytes/char':>11}")
    print("  " + "-" * 45)
    for name, word in samples:
        n_chars = len(word)                       # how many Unicode characters
        n_bytes = len(word.encode("utf-8"))       # how many bytes on disk
        print(f"  {name:<10} {word:<8} {n_chars:>6} {n_bytes:>6} {n_bytes/n_chars:>11.1f}")
    print("  -> Latin = 1.0 byte/char, Devanagari & Telugu = 3.0 bytes/char.")
    print("     Nothing you do changes this; it's how UTF-8 encodes these scripts.\n")



 
# --------------------------------------------------------------------------------------
# PART B — the byte-level baseline "fertility" for each full page
# --------------------------------------------------------------------------------------
# Fertility normally means (tokens / words). We have no tokenizer yet, so we use the
# crudest possible stand-in: (bytes / words). It answers "if every byte were its own
# token, how many tokens would each word cost?" — the absolute worst case.
# --------------------------------------------------------------------------------------
def main():
    show_why()
 
    print("PART B · byte-level fertility per page  (bytes / words)")
    print(f"  {'language':<10} {'words':>8} {'bytes':>10} {'bytes/word':>12}")
    print("  " + "-" * 44)
 
    fertility = {}
    for lang, name in LANGS.items():
        text = load(lang)
        words = text.split()                       # split on whitespace = our "words"
        n_words = len(words)
        n_bytes = len(text.encode("utf-8"))         # total UTF-8 bytes of the page
        fertility[lang] = n_bytes / n_words         # the crude baseline number
        print(f"  {name:<10} {n_words:>8,} {n_bytes:>10,} {fertility[lang]:>12.2f}")
 
    # --- the score, computed exactly like the assignment: 1000 / (worst - best) ---
    values = sorted(fertility.values())
    best, worst = values[0], values[-1]            # X1 (smallest) and X4 (largest)
    gap = worst - best
    score = 1000 / gap if gap > 0 else float("inf")
 
    print("  " + "-" * 44)
    print(f"\n  best  (X1) = {best:6.2f} bytes/word   (this will be English)")
    print(f"  worst (X4) = {worst:6.2f} bytes/word   (an Indic language)")
    print(f"  gap        = {gap:6.2f}")
    print(f"  BASELINE SCORE = 1000 / gap = {score:,.1f}")
 
    print("\n  This score is TERRIBLE on purpose. The gap is huge because English is")
    print("  ~1 byte/char and the Indic scripts are ~3 bytes/char. Every phase after")
    print("  this exists to close that gap — a real BPE tokenizer will merge those")
    print("  expensive multi-byte characters into single tokens and pull the Indic")
    print("  numbers down toward English. Beat this score.")
 
 
if __name__ == "__main__":
    main()