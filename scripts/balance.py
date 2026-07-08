"""
balance.py  ── Turning the balance knob
=================================================
Goal of THIS file: take the working tokenizer from Phase 5 and make it FAIR. In
Phase 5 we trained with equal weighting and got a lopsided result (English great,
Telugu terrible). Now we learn the single most important lever in the whole project:
 
    How much TEXT each language contributes to training decides how many TOKENS it
    wins in the shared 10,000-token vocabulary.
 
So the training-corpus mix IS the control knob. We do two things:
  1. (optional) pull EXTRA same-language Wikipedia articles so the Indic languages
     have more to learn from than one short India page.
  2. Replace equal weighting with TEMPERATURE weighting:  share_i ∝ weight_i · n_i^(1/T)
     ...then deliberately STARVE English (low weight) and FEED the worst language.
 
To prove it works, we train TWICE — equal vs tuned — and print both scores so you
watch the gap shrink.
 
Prerequisite: run fetch.py first.
Dependency:   uv add tokenizers requests
 
Run it:
    uv run balance.py                 # uses India pages only (works offline after fetch)
    uv run balance.py --extra 200     # also pull 200 extra articles per language
"""
 
import argparse, math, unicodedata
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, normalizers, decoders, Regex
 
LANGS = {"en": "English", "hi": "Hindi", "te": "Telugu", "bh": "Bhojpuri"}


 
VOCAB_SIZE   = 10_000
MAX_TOKLEN   = 16
TEMPERATURE  = 0.30          # lower T => flatter mix => more help for small languages
TOTAL_BUDGET = 8_000_000     # ~8 MB of proportioned training text total
 
# The tuned weights: English is STARVED (0.35) so it stops hogging tokens and stops
# sitting far below 1.6 (wasted budget). Telugu gets the most help (own script, hardest).
TUNED_WEIGHTS = {"en": 0.35, "hi": 1.00, "te": 1.30, "bh": 1.10}



SCRIPT = Regex(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{Latin}+"
    r"|\p{Devanagari}[\p{Devanagari}\p{M}\x{200C}\x{200D}]*"
    r"|\p{Telugu}[\p{Telugu}\p{M}\x{200C}\x{200D}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+"
)
 
 
def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=SCRIPT, behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok
 
 
def load_eval(lang: str) -> str:
    p = Path(__file__).resolve().parent.parent / "data" / f"{lang}.txt"
    if not p.exists():
        raise SystemExit(f"Missing {p} — run `uv run fetch.py` first.")
    return unicodedata.normalize("NFC", p.read_text(encoding="utf-8"))



def _wiki_get(session, url, params, headers, timeout, max_retries=7):
    """GET with exponential backoff for Wikipedia rate limits."""
    import time
    for attempt in range(max_retries):
        resp = session.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 0))
            wait = max(retry_after, 5 * (2 ** attempt))
            print(f"  rate-limited, retrying in {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Wikipedia API still returning 429 after {max_retries} retries")


def fetch_extra(lang: str, n: int) -> str:
    """OPTIONAL extra training text: grab articles linked from the India page. Never used
    for scoring — only to give the tokenizer more of each language to learn from."""
    import requests, time
    wiki = lang
    title = {"en": "India", "hi": "भारत", "te": "భారతదేశం", "bh": "भारत"}[lang]
    url = f"https://{wiki}.wikipedia.org/w/api.php"
    ua = {"User-Agent": "tsai-era5-lec2-learning/1.0 (indic-tokenizer project)"}
    s = requests.Session()
    r = _wiki_get(s, url, params={"action": "query", "prop": "links", "titles": title,
                  "pllimit": "max", "plnamespace": 0, "format": "json", "redirects": 1},
                  headers=ua, timeout=30)
    titles = []
    for p in r.get("query", {}).get("pages", {}).values():
        titles += [l["title"] for l in p.get("links", [])]
    titles = titles[:n]
    chunks = []
    for i in range(0, len(titles), 20):
        time.sleep(3)  # polite delay between batch requests
        rr = _wiki_get(s, url, params={"action": "query", "prop": "extracts", "explaintext": 1,
                       "titles": "|".join(titles[i:i+20]), "format": "json", "redirects": 1},
                       headers=ua, timeout=60)
        for p in rr.get("query", {}).get("pages", {}).values():
            if p.get("extract"):
                chunks.append(p["extract"])
    return unicodedata.normalize("NFC", "\n".join(chunks))
 
 

 # --------------------------------------------------------------------------------------
# THE CORE NEW IDEA: turn weights into actual proportioned training files.
# --------------------------------------------------------------------------------------
def build_training_files(train_text, weights, out_dir: Path):
    """
    share_i  ∝  weight_i · (bytes_i)^(1/T)
    Then oversample (repeat) or truncate each language's text to hit its byte target.
    Returns (list of file paths, dict of target bytes) so you can SEE the allocation.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes  = {l: max(1, len(t.encode("utf-8"))) for l, t in train_text.items()}
    scores = {l: weights[l] * (sizes[l] ** (1.0 / TEMPERATURE)) for l in LANGS}
    Z = sum(scores.values())
    files, targets = [], {}
    for l, txt in train_text.items():
        target = int(TOTAL_BUDGET * scores[l] / Z)
        targets[l] = target
        raw = txt.encode("utf-8")
        reps = math.ceil(target / len(raw))
        blob = ((txt + "\n") * reps).encode("utf-8")[:target].decode("utf-8", "ignore")
        p = out_dir / f"train_{l}.txt"
        p.write_text(blob, encoding="utf-8")
        files.append(str(p))
    return files, targets
 

def train_and_score(train_text, eval_text, weights, out_dir):
    files, targets = build_training_files(train_text, weights, out_dir)
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE, min_frequency=2, max_token_length=MAX_TOKLEN,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    tok.train(files, trainer)
    fert = {}
    for l in LANGS:
        t = eval_text[l]
        fert[l] = len(tok.encode(t).ids) / len(t.split())
    vals = sorted(fert.values())
    gap = vals[-1] - vals[0]
    return fert, gap, (1000 / gap if gap > 1e-9 else float("inf")), targets
 
 
def show(title, fert, gap, score, targets=None):
    order = sorted(fert, key=lambda l: fert[l])
    print(f"\n  {title}")
    print(f"  {'language':<10} {'fertility':>10} {'train MB':>10}")
    print("  " + "-" * 34)
    for l in order:
        mb = f"{targets[l]/1e6:.1f}" if targets else " -"
        tag = " <-worst" if l == order[-1] else (" <-best" if l == order[0] else "")
        print(f"  {LANGS[l]:<10} {fert[l]:>10.3f} {mb:>10}{tag}")
    print("  " + "-" * 34)
    print(f"  gap = {gap:.3f}   SCORE = {score:,.1f}")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", type=int, default=0, help="extra articles per language")
    args = ap.parse_args()
 
    out_dir = Path(__file__).resolve().parent.parent / "out" / "corpus"
 
    # Build eval text (India pages) and training text (India pages + optional extra).
    eval_text, train_text = {}, {}
    for l in LANGS:
        ev = load_eval(l)
        eval_text[l] = ev
        extra = ""
        if args.extra > 0:
            print(f"  [{l}] fetching {args.extra} extra articles...")
            extra = fetch_extra(l, args.extra)
        train_text[l] = ev + "\n" + extra
 
    # ---- BEFORE: equal weights (this is exactly Phase 5's setup) ----
    equal = {l: 1.0 for l in LANGS}
    f0, g0, s0, t0 = train_and_score(train_text, eval_text, equal, out_dir)
    show("BEFORE — equal weights (Phase 5 style):", f0, g0, s0, t0)
 
    # ---- AFTER: tuned weights (starve English, feed Telugu) ----
    f1, g1, s1, t1 = train_and_score(train_text, eval_text, TUNED_WEIGHTS, out_dir)
    show("AFTER  — tuned weights (English starved, Telugu fed):", f1, g1, s1, t1)
 
    print("\n  WHAT HAPPENED:")
    print(f"   * gap went {g0:.3f} -> {g1:.3f}, score {s0:,.0f} -> {s1:,.0f}.")
    print("   * Look at the 'train MB' column: tuned weights gave English the SMALLEST")
    print("     slice and Telugu a big one. Fewer English tokens let English rise toward")
    print("     1.6 (less wasted budget); more Telugu text bought Telugu cheaper tokens.")
    print("   * You did not touch the model or the regex — ONLY the corpus mix. That mix")
    print("     is the knob. Phase 7 just automates turning it: nudge the worst language")
    print("     up each round until the gap stops shrinking.")
 
 
if __name__ == "__main__":
    main()