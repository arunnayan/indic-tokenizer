"""
train_basic.py  ── Your first REAL tokenizer
======================================================
Goal of THIS file: assemble a working BPE tokenizer and train it. No balancing yet —
we feed the four India pages in EQUAL, as-is. The point is to (1) learn how the
tokenizers library fits together, (2) get a real fertility score that beats the
byte-level baseline from Phase 2, and (3) see which language is worst so Phase 6
has a clear target.
 
This file stacks the three ideas from the earlier phases:
    Phase 3  ->  normalizers.NFC()          (one canonical spelling)
    Phase 4  ->  the script-aware Split()    (keep each script in its own lane)
    Phase 5  ->  BPE training on top of both
 
Prerequisite: run fetch.py first (needs data/en.txt, hi.txt, te.txt, bh.txt).
Dependency:   uv add tokenizers
 
Run it:
    uv run train_basic.py
"""
 
 
'''

                                Raw text
                                    ↓
                                Normalizer
                                    ↓
                                PreTokenizer
                                    ↓
                                Model (BPE)
                                    ↓
                                Trainer
                                    ↓
                                Vocabulary
                                    ↓
                                Decoder
'''



# pre_tokenizers
# Hello भारत

# ↓

# Hello
# भारत



'''


Training Files
────────────────────────────
English
Hindi
Telugu
Bhojpuri
        │
        ▼

Normalizer (NFC)
────────────────────────────
Fix equivalent Unicode forms

        │
        ▼

SCRIPT PreTokenizer
────────────────────────────
English | Hindi | Telugu | Numbers | Punctuation

        │
        ▼

ByteLevel
────────────────────────────
Convert UTF-8 bytes into byte symbols

        │
        ▼

BPE Trainer
────────────────────────────
Learn 10,000 shared tokens
(max token length = 16)

        │
        ▼

Final Tokenizer


'''
import unicodedata
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, normalizers, decoders, Regex
 
LANGS = {"en": "English", "hi": "Hindi", "te": "Telugu", "bh": "Bhojpuri"}
 
VOCAB_SIZE = 10_000     # the total token budget shared across all four languages
MAX_TOKLEN = 16         # max chars per token; long enough for Indic conjuncts (क्ष, त्र)




SCRIPT = Regex(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"                          # English contractions
    r"|[^\r\n\p{L}\p{N}]?\p{Latin}+"                          # Latin (English) words
    r"|\p{Devanagari}[\p{Devanagari}\p{M}\x{200C}\x{200D}]*"  # Hindi + Bhojpuri
    r"|\p{Telugu}[\p{Telugu}\p{M}\x{200C}\x{200D}]*"          # Telugu
    r"|\p{N}"                                                 # digits
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"                             # punctuation
    r"|\s*[\r\n]"                                             # newlines
    r"|\s+"                                                   # whitespace
)



def build_tokenizer() -> Tokenizer:
    """
    Wire up an untrained BPE tokenizer. Read this top to bottom — it is the whole
    'shape' of a tokenizer:
        model        = BPE               (the thing that learns merges)
        normalizer   = NFC               (Phase 3: one canonical spelling, always)
        pre_tokenizer= Split + ByteLevel (Phase 4: script lanes, then byte encoding)
        decoder      = ByteLevel         (reverses the byte encoding when decoding)
    """
    tok = Tokenizer(models.BPE())
 
    # Normalizer runs on EVERY encode, at train and eval time both — impossible to desync.
    tok.normalizer = normalizers.NFC()
 
    # Two steps in order: first split into script-pure chunks, then GPT-2 byte-encode each.
    # use_regex=False tells ByteLevel not to re-split what SCRIPT already split.
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=SCRIPT, behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
 
    # Decoder undoes ByteLevel so encode->decode returns the original text.
    tok.decoder = decoders.ByteLevel()
    return tok
 
def load(lang: str) -> str:
    path = Path(__file__).resolve().parent.parent / "data" / f"{lang}.txt"
    if not path.exists():
        raise SystemExit(f"Missing {path} — run `uv run fetch.py` first.")
    return path.read_text(encoding="utf-8")



'''
               Input Text
                    │
                    ▼
            Normalize (NFC)
                    │
                    ▼
              Count Words
                    │
                    ▼
        Encode using Tokenizer
                    │
                    ▼
              Count Tokens
                    │
                    ▼
      tokens ÷ words = Fertility
'''
def fertility(tok: Tokenizer, text: str) -> float:
    """tokens / words, both measured after NFC, one consistent rule for every language."""
    text = unicodedata.normalize("NFC", text)
    words = text.split()
    return len(tok.encode(text).ids) / len(words)






def main():
    data_dir = Path(__file__).resolve().parent.parent / "data"
 
    # ---- TRAIN (equal weighting: just the four files, whatever sizes they are) ----
    files = [str(data_dir / f"{l}.txt") for l in LANGS]
    for f in files:
        if not Path(f).exists():
            raise SystemExit(f"Missing {f} — run `uv run fetch.py` first.")
 
    print(f"Training a BPE tokenizer (target vocab {VOCAB_SIZE:,}) on the four pages, equal weight...\n")
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,                                     # a merge must appear >= 2 times
        max_token_length=MAX_TOKLEN,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # seed all 256 bytes...
        show_progress=False,
    )
    tok.train(files, trainer)
    # ...seeding all 256 bytes means EVERY possible byte is representable, so there is
    # never an <|unk|> token and encode->decode is always byte-perfect (proven below).
    print(f"Done. Actual vocab size reached: {tok.get_vocab_size():,}")
    print("(If this is well under 10,000, the training text was simply too small to")
    print(" find that many frequent merges — real Wikipedia pages fill much more of it.)\n")
 
    # ---- SCORE (fertility on each India page) ----
    fert = {l: fertility(tok, load(l)) for l in LANGS}
    order = sorted(fert, key=lambda l: fert[l])       # ascending: best first, worst last
    best, worst = order[0], order[-1]
    gap = fert[worst] - fert[best]
    score = 1000 / gap if gap > 1e-9 else float("inf")
 
    print("  language     fertility (tokens/word)")
    print("  " + "-" * 38)
    for l in order:
        tag = "  <- worst (X4)" if l == worst else ("  <- best (X1)" if l == best else "")
        print(f"  {LANGS[l]:<10}   {fert[l]:>8.3f}{tag}")
    print("  " + "-" * 38)
    print(f"  gap (X4 - X1) = {gap:.3f}")
    print(f"  SCORE = 1000 / gap = {score:,.1f}")
 
    # ---- ROUNDTRIP (prove encode -> decode is lossless) ----
    sample = "भारत is India · భారతదేశం · भोजपुरी"
    ids = tok.encode(sample).ids
    back = tok.decode(ids)
    ok = unicodedata.normalize("NFC", sample).strip() == unicodedata.normalize("NFC", back).strip()
    print(f"\n  roundtrip: {len(ids)} tokens  ->  decoded matches original? {ok}")
 
    print("\n  WHAT TO NOTICE:")
    print("   * This score should CRUSH the Phase 2 byte-level baseline — BPE merged those")
    print("     expensive multi-byte characters into whole-word tokens.")
    print(f"   * But it is UNBALANCED: '{LANGS[worst]}' is the worst language. With equal")
    print("     weighting, whichever language had the most text won more of the tokens.")
    print("   * English is probably far below 1.6 (wasted budget). Phase 6 fixes both by")
    print("     starving English and feeding the worst language more text.")
 
 
if __name__ == "__main__":
    main()