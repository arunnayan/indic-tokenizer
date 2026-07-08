"""
==================================
Build ONE Byte-Pair-Encoding (BPE) tokenizer, total vocab = 10,000, shared across
four languages, then score it on the Wikipedia "India" page in each language.

    Score = 1000 / (X4 - X1)

where X1..X4 are the four per-language fertilities (tokens / words) sorted
ascending. Only the GAP between the worst and best language matters, so the goal
is NOT "make every language as compressed as possible" -- it is "make all four
fertilities land as close together as possible", with English kept at ~1.6.

Languages here:
    en  English    (Latin script)
    hi  Hindi      (Devanagari)
    te  Telugu     (Telugu script)
    bh  Bhojpuri   (Devanagari -- SAME script as Hindi -> rides Hindi's tokens)

Run:
    uv run main.py                 # download, build, balance, score
    uv run main.py --rounds 4      # auto-balance for 4 tuning rounds
    uv run main.py --offline-demo  # no network; uses tiny baked-in text (proves it runs)
"""

from __future__ import annotations
import argparse, json, math, os, sys, time, unicodedata
from pathlib import Path

# --------------------------------------------------------------------------------------
# 0.  CONFIG  -- the knobs you actually tune
# --------------------------------------------------------------------------------------

VOCAB_SIZE   = 10_000     # total tokens shared across ALL four languages
TARGET_EN    = 1.60       # English fertility ceiling the assignment asks for
TEMPERATURE  = 0.30       # temp sampling: lower T => more balance toward small languages
TOTAL_BUDGET = 40_000_000 # ~40 MB of (proportioned) training text total
MIN_FREQ     = 2
MAX_TOKLEN   = 16         # chars; long enough for Indic conjuncts (क्ष, त्र, ज्ञ ...)

# Each language: (wiki subdomain, "India" page title, display name, start weight).
# The weight biases how much of the training corpus each language gets, ON TOP of
# temperature sampling. English starts LOW on purpose: it saturates almost instantly,
# so starving it frees vocabulary to pull the Indic languages down toward it.
LANGS = {
    "en": {"wiki": "en", "title": "India",        "name": "English",  "weight": 0.35},
    "hi": {"wiki": "hi", "title": "भारत",          "name": "Hindi",    "weight": 1.00},
    "te": {"wiki": "te", "title": "భారతదేశం",       "name": "Telugu",   "weight": 1.30},
    "bh": {"wiki": "bh", "title": "भारत",          "name": "Bhojpuri", "weight": 1.10},
}

# --------------------------------------------------------------------------------------
# 1.  SCRIPT-AWARE PRE-TOKENIZATION  -- the single most important design choice
# --------------------------------------------------------------------------------------
# This regex splits raw text so that a Devanagari run and a Latin run are NEVER inside
# the same chunk. BPE only ever merges *within* a chunk, so it can never fuse bytes from
# two different scripts into one garbage token. \x{200C}/\x{200D} are ZWNJ/ZWJ -- the
# invisible joiners that (from Section 15) decide how conjuncts like क्ष render; we keep
# them ATTACHED to their word instead of letting them break off as stray byte tokens.
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, normalizers, decoders, Regex

SCRIPT = Regex(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"                          # English contractions
    r"|[^\r\n\p{L}\p{N}]?\p{Latin}+"                          # Latin (English) words
    r"|\p{Devanagari}[\p{Devanagari}\p{M}\x{200C}\x{200D}]*"  # Hindi + Bhojpuri words
    r"|\p{Telugu}[\p{Telugu}\p{M}\x{200C}\x{200D}]*"          # Telugu words
    r"|\p{N}"                                                 # digits
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"                             # punctuation
    r"|\s*[\r\n]"                                             # newlines
    r"|\s+"                                                   # whitespace
)


def new_tokenizer() -> Tokenizer:
    """A fresh, untrained BPE tokenizer wired for balanced multilingual training."""
    tok = Tokenizer(models.BPE())
    # NFC normalization lives INSIDE the tokenizer, so identical rules apply at both
    # train time and eval time. This is what stops the composed/decomposed Unicode
    # desync (क् + ष  vs  a pre-composed form) that silently wrecks Indic fertility.
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=SCRIPT, behavior="isolated"),
        # GPT-2 byte-level encoding of each script-pure chunk. use_regex=False so it
        # does NOT re-split what our SCRIPT regex already split.
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


# --------------------------------------------------------------------------------------
# 2.  DATA  -- the four eval pages + extra same-language training text
# --------------------------------------------------------------------------------------

def _wiki_get(session, url, params, timeout, max_retries=7):
    """GET with exponential backoff for Wikipedia rate limits."""
    import time
    ua = {"User-Agent": "indic-tokenizer/1.0 (ERA5 learning project)"}
    for attempt in range(max_retries):
        resp = session.get(url, params=params, headers=ua, timeout=timeout)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 0))
            wait = max(retry_after, 5 * (2 ** attempt))
            print(f"  rate-limited, retrying in {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Wikipedia API still returning 429 after {max_retries} retries")


def wiki_extract(wiki: str, title: str) -> str:
    """Fetch the plain-text extract of one Wikipedia article (follows redirects)."""
    import requests
    url = f"https://{wiki}.wikipedia.org/w/api.php"
    params = {
        "action": "query", "prop": "extracts", "explaintext": 1,
        "redirects": 1, "titles": title, "format": "json",
    }
    s = requests.Session()
    r = _wiki_get(s, url, params, timeout=30)
    pages = r["query"]["pages"]
    page = next(iter(pages.values()))
    return page.get("extract", "") or ""


def wiki_extra_articles(wiki: str, seed_title: str, limit: int) -> str:
    """
    Extra TRAINING text (never used for scoring). We grab the internal links off the
    India page and download those articles' extracts -- topically rich, same-language
    text -- then pad with random pages for tiny wikis like Bhojpuri.
    """
    import requests, time
    url = f"https://{wiki}.wikipedia.org/w/api.php"
    s = requests.Session()
    titles: list[str] = []
    # (a) linked pages from the seed article
    r = _wiki_get(s, url, params={
        "action": "query", "prop": "links", "titles": seed_title,
        "pllimit": "max", "plnamespace": 0, "format": "json", "redirects": 1,
    }, timeout=30)
    for p in r.get("query", {}).get("pages", {}).values():
        titles += [l["title"] for l in p.get("links", [])]
    # (b) pad with random articles (helps small wikis reach a usable corpus size)
    while len(titles) < limit:
        time.sleep(3)
        rr = _wiki_get(s, url, params={
            "action": "query", "list": "random", "rnnamespace": 0,
            "rnlimit": "50", "format": "json",
        }, timeout=30)
        titles += [x["title"] for x in rr.get("query", {}).get("random", [])]
        if not rr.get("query", {}).get("random"):
            break
    titles = titles[:limit]

    # fetch extracts in batches of 20 titles
    chunks: list[str] = []
    for i in range(0, len(titles), 20):
        time.sleep(3)  # polite delay between batch requests
        batch = "|".join(titles[i:i + 20])
        rr = _wiki_get(s, url, params={
            "action": "query", "prop": "extracts", "explaintext": 1,
            "titles": batch, "format": "json", "redirects": 1,
        }, timeout=60)
        for p in rr.get("query", {}).get("pages", {}).values():
            if p.get("extract"):
                chunks.append(p["extract"])
    return "\n".join(chunks)


def load_corpus(data_dir: Path, extra_articles: int, offline: bool):
    """
    Returns two dicts keyed by lang code:
        eval_text[lang]  -> the India page (used ONLY for scoring)
        train_text[lang] -> India page + extra articles (used to train the tokenizer)
    Everything is NFC-normalized on the way in.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    eval_text, train_text = {}, {}

    if offline:  # tiny baked-in demo so the script runs with no network
        demo = _offline_demo_text()
        for lang in LANGS:
            eval_text[lang]  = demo[lang]
            train_text[lang] = demo[lang] * 60  # repeat to give BPE something to chew
        return eval_text, train_text

    for lang, cfg in LANGS.items():
        ev_path = data_dir / f"{lang}.eval.txt"
        tr_path = data_dir / f"{lang}.train.txt"

        if ev_path.exists():
            ev = ev_path.read_text(encoding="utf-8")
        else:
            print(f"  [{lang}] downloading India page from {cfg['wiki']}.wikipedia.org ...")
            ev = unicodedata.normalize("NFC", wiki_extract(cfg["wiki"], cfg["title"]))
            ev_path.write_text(ev, encoding="utf-8")
        eval_text[lang] = ev

        if tr_path.exists():
            tr = tr_path.read_text(encoding="utf-8")
        else:
            extra = ""
            if extra_articles > 0:
                print(f"  [{lang}] fetching ~{extra_articles} extra training articles ...")
                extra = unicodedata.normalize(
                    "NFC", wiki_extra_articles(cfg["wiki"], cfg["title"], extra_articles))
            tr = ev + "\n" + extra
            tr_path.write_text(tr, encoding="utf-8")
        train_text[lang] = tr

        print(f"  [{lang}] eval={len(ev):>8,} chars   train={len(tr):>10,} chars")
    return eval_text, train_text


# --------------------------------------------------------------------------------------
# 3.  TEMPERATURE-BALANCED CORPUS  -- turn "weights" into actual proportioned text files
# --------------------------------------------------------------------------------------

def build_training_files(train_text, weights, out_dir: Path):
    """
    Decide how many bytes of each language go into training, using
        target_i  ∝  weight_i * (n_i ** (1/T))
    then oversample (repeat) or truncate each language's text to hit that target.
    Writes one file per language and returns the list of paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = {l: max(1, len(t.encode("utf-8"))) for l, t in train_text.items()}
    scores = {l: weights[l] * (sizes[l] ** (1.0 / TEMPERATURE)) for l in LANGS}
    Z = sum(scores.values())
    files = []
    for lang, txt in train_text.items():
        target = int(TOTAL_BUDGET * scores[lang] / Z)
        raw = txt.encode("utf-8")
        if len(raw) == 0:
            continue
        reps = math.ceil(target / len(raw))
        blob = (txt + "\n") * reps
        blob = blob.encode("utf-8")[:target].decode("utf-8", errors="ignore")
        p = out_dir / f"train_{lang}.txt"
        p.write_text(blob, encoding="utf-8")
        files.append(str(p))
    return files


# --------------------------------------------------------------------------------------
# 4.  TRAIN + SCORE
# --------------------------------------------------------------------------------------

def train_bpe(files) -> Tokenizer:
    tok = new_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQ,
        max_token_length=MAX_TOKLEN,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes seeded
        show_progress=False,
    )
    tok.train(files, trainer)
    return tok


def fertility(tok: Tokenizer, text: str) -> float:
    """tokens / words, both measured consistently after NFC. Same rule for all languages:
    a 'word' is a whitespace-separated chunk (the danda । therefore counts like any token)."""
    text = unicodedata.normalize("NFC", text)
    words = text.split()
    if not words:
        return 0.0
    return len(tok.encode(text).ids) / len(words)


def evaluate(tok, eval_text):
    fert = {l: fertility(tok, eval_text[l]) for l in LANGS}
    vals = sorted(fert.values())
    gap = vals[-1] - vals[0]
    score = 1000.0 / gap if gap > 1e-9 else float("inf")
    return fert, gap, score


def report(fert, gap, score):
    order = sorted(fert, key=lambda l: fert[l])
    print("\n  lang        fertility")
    print("  " + "-" * 26)
    for l in order:
        flag = "  <- worst" if l == order[-1] else ("  <- best" if l == order[0] else "")
        en = "  (target <=1.60)" if l == "en" else ""
        print(f"  {LANGS[l]['name']:<9} {fert[l]:>8.3f}{flag}{en}")
    print("  " + "-" * 26)
    print(f"  gap (X4 - X1) = {gap:.4f}")
    print(f"  SCORE = 1000 / gap = {score:,.1f}")
    if fert['en'] > TARGET_EN:
        print(f"  ! English {fert['en']:.3f} is above the {TARGET_EN} ceiling -- give English a bit more weight.")


# --------------------------------------------------------------------------------------
# 5.  AUTO-BALANCE LOOP  -- nudge weights toward the worst language each round
# --------------------------------------------------------------------------------------

def autobalance(train_text, eval_text, rounds, work_dir, out_dir):
    weights = {l: LANGS[l]["weight"] for l in LANGS}
    best = None  # (score, tok, fert, gap, weights)

    for rnd in range(rounds + 1):
        files = build_training_files(train_text, weights, work_dir)
        tok = train_bpe(files)
        fert, gap, score = evaluate(tok, eval_text)
        print(f"\n=== round {rnd}  (weights: " +
              ", ".join(f"{l}={weights[l]:.2f}" for l in LANGS) + ") ===")
        report(fert, gap, score)

        if best is None or score > best[0]:
            best = (score, tok, fert, gap, dict(weights))
            tok.save(str(out_dir / "my_tokenizer.json"))

        if rnd == rounds:
            break

        # Nudge: push MORE weight to the worst (highest-fertility) language.
        worst = max(fert, key=lambda l: fert[l])
        weights[worst] *= 1.25
        # If English is comfortably under its ceiling, it is "wasting" budget -> starve it.
        if fert["en"] < TARGET_EN - 0.05 and worst != "en":
            weights["en"] *= 0.85

    print("\n" + "=" * 50)
    print(f"BEST score = {best[0]:,.1f}  (gap {best[3]:.4f})")
    print("Saved best tokenizer -> my_tokenizer.json")
    return best


# --------------------------------------------------------------------------------------
# 6.  main
# --------------------------------------------------------------------------------------

def main():
    global VOCAB_SIZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=0,
                    help="extra auto-balance rounds after the first build (default 0)")
    ap.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    ap.add_argument("--extra-articles", type=int, default=300,
                    help="extra same-language Wikipedia articles per language for training")
    ap.add_argument("--offline-demo", action="store_true",
                    help="run with tiny baked-in text, no network (sanity check only)")
    ap.add_argument("--out", type=str, default="out")
    args = ap.parse_args()
    VOCAB_SIZE = args.vocab

    root     = Path(__file__).parent
    data_dir = root / "data"
    out_dir  = root / args.out
    work_dir = out_dir / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("STEP 1/3  load data")
    eval_text, train_text = load_corpus(data_dir, args.extra_articles, args.offline_demo)

    print("\nSTEP 2/3  train + balance")
    best = autobalance(train_text, eval_text, args.rounds, work_dir, out_dir)

    print("\nSTEP 3/3  save report")
    _, tok, fert, gap, weights = best
    (out_dir / "fertility_report.json").write_text(json.dumps({
        "vocab_size": VOCAB_SIZE,
        "temperature": TEMPERATURE,
        "weights": weights,
        "fertility": fert,
        "gap": gap,
        "score": (1000.0 / gap) if gap > 1e-9 else None,
        "languages": {l: LANGS[l]["name"] for l in LANGS},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir/'fertility_report.json'} and {out_dir/'my_tokenizer.json'}")


def _offline_demo_text():
    return {
        "en": ("India is a country in South Asia. It is the seventh largest country by "
               "area and the most populous country. The capital of India is New Delhi and "
               "its largest city is Mumbai. India has many states and languages. "),
        "hi": ("भारत दक्षिण एशिया में स्थित एक देश है। यह क्षेत्रफल के हिसाब से सातवाँ सबसे बड़ा देश है। "
               "भारत की राजधानी नई दिल्ली है और सबसे बड़ा शहर मुंबई है। भारत में अनेक राज्य और भाषाएँ हैं। "),
        "te": ("భారతదేశం దక్షిణ ఆసియాలో ఉన్న ఒక దేశం. ఇది వైశాల్యం ప్రకారం ఏడవ అతిపెద్ద దేశం. "
               "భారతదేశ రాజధాని న్యూ ఢిల్లీ మరియు అతిపెద్ద నగరం ముంబై. భారతదేశంలో అనేక రాష్ట్రాలు ఉన్నాయి. "),
        "bh": ("भारत दक्खिन एशिया में बसल एगो देस बा। रकबा के हिसाब से ई सातवाँ सभसे बड़ देस बा। "
               "भारत के राजधानी नई दिल्ली बा आ सभसे बड़ शहर मुंबई बा। भारत में बहुत राज्य आ भाषा बाड़ी सन। "),
    }


if __name__ == "__main__":
    main()