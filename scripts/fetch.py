"""
fetch.py  ── Get the raw material
===========================================
Goal of THIS file (and nothing more): download the Wikipedia "India" page in four
languages and save each to data/<lang>.txt, then print how big each one is.
 
No tokenizer, no scoring yet. We are just getting real multilingual text onto disk
so we can look at it. Everything later in the project is built on top of these files.
 
Run it:
    uv run fetch.py
"""

import requests            # the HTTP library — sends the web request to Wikipedia
from pathlib import Path   # a nicer way to work with file paths than raw strings



# --------------------------------------------------------------------------------------
# The four languages. Each entry is (wiki subdomain, the article's title in that language).
#
#   en  -> en.wikipedia.org, article "India"
#   hi  -> hi.wikipedia.org, article "भारत"        (Hindi,    Devanagari script)
#   te  -> te.wikipedia.org, article "భారతదేశం"    (Telugu,   Telugu script)
#   bh  -> bh.wikipedia.org, article "भारत"        (Bhojpuri, ALSO Devanagari script)
#
# Notice Hindi and Bhojpuri share the same title "भारत" — because they share the script.
# That shared script is the reason those two will cluster together later.
# --------------------------------------------------------------------------------------


LANGS = {
    "en": ("en", "India"),
    "hi": ("hi", "भारत"),
    "te": ("te", "భారతదేశం"),
    "bh": ("bh", "भारत"),
}


def fetch_page(wiki: str, title: str) -> str:
    """
    Download ONE Wikipedia article as plain text.
 
    'wiki'  is the subdomain, e.g. "hi" for hi.wikipedia.org
    'title' is the article name in that language, e.g. "भारत"
    Returns the article body as a single string.
    """
    # Every Wikipedia language has the same API endpoint, just a different subdomain.
    url = f"https://{wiki}.wikipedia.org/w/api.php"
 
    # These parameters tell the API exactly what we want. This is the key line:
    params = {
        "action": "query",     # "I want to read data" (as opposed to editing, etc.)
        "prop": "extracts",    # give me the article's text content
        "explaintext": 1,      # as PLAIN TEXT — strip all the HTML/wiki markup for us
        "redirects": 1,        # if the title redirects (e.g. "India" -> "Republic of India"),
                               #   follow it automatically instead of returning nothing
        "titles": title,       # which article
        "format": "json",      # return the answer as JSON so Python can parse it
    }
 
    # A User-Agent is just polite identification; Wikipedia asks bots to include one.
    headers = {"User-Agent": "indic-tokenizer/1.0"}
 
    # Send the request and get the response back.
    response = requests.get(url, params=params, headers=headers, timeout=30)
    response.raise_for_status()          # if the server returned an error, stop loudly
 
    # The JSON we get back is nested. It looks roughly like:
    #   { "query": { "pages": { "<some_page_id>": { "title": ..., "extract": "..." } } } }
    # The page id (that "<some_page_id>") is an unpredictable number, so instead of
    # guessing it, we just grab the first (and only) value in the "pages" dict.
    pages = response.json()["query"]["pages"]
    page = next(iter(pages.values()))    # first value in the dict = our one article
 
    # .get("extract", "") returns the text, or an empty string if the page was missing.
    return page.get("extract", "") or ""
 
 
def main():
    # Make a data/ folder next to this file (does nothing if it already exists).
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
 
    print("Downloading the 'India' page in four languages...\n")
 
    for lang, (wiki, title) in LANGS.items():
        text = fetch_page(wiki, title)               # download
        out_path = data_dir / f"{lang}.txt"          # e.g. data/hi.txt
        out_path.write_text(text, encoding="utf-8")  # save (utf-8 is required for Indic text)
 
        # Print the size and a short preview so you can SEE the text, not just trust it.
        preview = text[:80].replace("\n", " ")
        print(f"  [{lang}] {title:<12} -> {out_path}")
        print(f"        {len(text):>7,} characters")
        print(f"        preview: {preview}...\n")
 
    print("Done. Now open the four files in data/ and look at them.")
    print("Notice: the pages are DIFFERENT SIZES. That size difference matters later,")
    print("because how much text each language has affects how many tokens it gets.")

if __name__ == "__main__":
    main()