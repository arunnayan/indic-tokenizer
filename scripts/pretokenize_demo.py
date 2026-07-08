"""
pretokenize_demo.py  ── Keeping scripts in their lanes
===============================================================
Goal of THIS file: build ONLY the pre-tokenizer — no model, no training — and watch
it chop a mixed-script sentence into pieces. The whole reason the finished tokenizer
works across four languages is decided here, before any learning happens.
 
The one idea: BPE learns by repeatedly merging the most frequent ADJACENT pair of
pieces. It can only ever merge pieces that sit inside the SAME chunk. So if we split
text such that a Devanagari run and a Latin run are never in the same chunk, BPE can
NEVER create a token that is half-Hindi, half-English. Pre-tokenization draws those
boundaries.
 
Dependency: uv add tokenizers   (no data files needed)
 
Run it:
    uv run pretokenize_demo.py
"""

import unicodedata
from tokenizers import pre_tokenizers, Regex


'''
                    Raw text
                        ↓
                    Regex pre-tokenizer
                        ↓
                    Chunks (words, numbers, punctuation)
                        ↓
                    BPE / WordPiece tokenizer
                        ↓
                    Final tokens
'''


 
# The same script-aware regex the real tokenizer uses. Each line is ONE "lane":
#   - one for Latin words, one for Devanagari (Hindi + Bhojpuri), one for Telugu,
#   - plus digits, punctuation, and whitespace.
# \x{200C}/\x{200D} (ZWNJ/ZWJ, the invisible joiners from Phase 3) live INSIDE the
# Indic lanes so they stay glued to their word instead of splitting off.
SCRIPT = Regex(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"                          # English contractions
    r"|[^\r\n\p{L}\p{N}]?\p{Latin}+"                          # Latin (English) words
    r"|\p{Devanagari}[\p{Devanagari}\p{M}\x{200C}\x{200D}]*"  # Devanagari (Hindi + Bhojpuri)
    r"|\p{Telugu}[\p{Telugu}\p{M}\x{200C}\x{200D}]*"          # Telugu
    r"|\p{N}"                                                 # digits
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"                             # punctuation
    r"|\s*[\r\n]"                                             # newlines
    r"|\s+"                                                   # whitespace
)
 


'''
Regex output
────────────────────────────
            Hello
            ज़मीन
            123
            !
            ␠

            │
            ▼

    script_of()

            │
            ▼

    Hello   → Latin
    ज़मीन   → Devanagari
    123     → digit
    !       → punct/other
    (space) → space

'''

def script_of(text: str) -> str:
    """Best-guess the script of a chunk, just so we can LABEL the lanes in the output."""
    for ch in text:
        if ch.isspace():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            return "other"
        if "LATIN" in name:       return "Latin"
        if "DEVANAGARI" in name:  return "Devanagari"
        if "TELUGU" in name:      return "Telugu"
        if "DIGIT" in name:       return "digit"
        return "punct/other"
    return "space"


'''
Example

input: Hello ज़मीन 123!

chunks:
'Hello'         span=(0, 5)   lane=Latin
' '             span=(5, 6)   lane=space
'ज़मीन'         span=(6,12)   lane=Devanagari
' '             span=(12,13)  lane=space
'123'           span=(13,16)  lane=digit
'!'             span=(16,17)  lane=punct/other
'''
def show(pt, label, text):
    print(f"\n{label}")
    print(f"  input: {text}")
    print("  chunks:")
    for chunk, span in pt.pre_tokenize_str(text):
        print(f"    {repr(chunk):<16} span={str(span):<10} lane={script_of(chunk)}")


'''
Raw text
     ↓
Script-aware regex (Split)
     ↓
Chunks
     ↓
ByteLevel encoding
     ↓
BPE learns merges
'''


def main():
    # The script-aware splitter (this is the whole point of the phase).
    script_pt = pre_tokenizers.Split(pattern=SCRIPT, behavior="isolated")
 
    # A naive alternative: split on whitespace only. Used for contrast.
    ws_pt = pre_tokenizers.Whitespace()
 
    print("=" * 68)
    print("PART A · script-aware splitting keeps every chunk in ONE lane")
    print("=" * 68)
    show(script_pt, "Split(SCRIPT):", "भारत is India · భారతదేశం and भोजपुरी too")
    print("\n  Notice: every chunk is a single script. A Devanagari chunk and a Latin")
    print("  chunk are never fused. BPE will only merge pieces WITHIN one of these,")
    print("  so a half-Hindi/half-English token is structurally impossible.")
 
    print("\n" + "=" * 68)
    print("PART B · why the naive whitespace splitter is dangerous")
    print("=" * 68)
    # When scripts touch with no space between them (very common: a word glued to a
    # number or Latin abbreviation), whitespace splitting keeps them in ONE chunk.
    show(ws_pt, "Whitespace() on 'भारत2024GDP':", "भारत2024GDP")
    print("\n  That single chunk mixes Devanagari + digits + Latin. If BPE trained on")
    print("  chunks like this, it could learn a garbage token spanning three scripts,")
    print("  burning vocabulary on something meaningless. The script-aware splitter")
    show(script_pt, "Split(SCRIPT) on the same 'भारत2024GDP':", "भारत2024GDP")
    print("  ...cleanly separates them into Devanagari | digits | Latin.")
 
    print("\n" + "=" * 68)
    print("PART C · the invisible joiners stay attached (Phase 3 payoff)")
    print("=" * 68)
    # A Devanagari word with a ZWJ in the middle should remain ONE chunk, not break.
    joined = "क्ष\u200Dत्र"           # two conjuncts glued by a ZERO WIDTH JOINER
    show(script_pt, "Split(SCRIPT) on a ZWJ-joined Devanagari word:", joined)
    print("  The joiner did NOT split the word — because \\x{200D} is inside the")
    print("  Devanagari lane. Left out, it would have broken off as a stray token.")
 
    print("\n" + "=" * 68)
    print("PART D · what the NEXT step (ByteLevel) does to each chunk")
    print("=" * 68)
    # After splitting, ByteLevel encodes each chunk's bytes into printable stand-in
    # characters (GPT-2 style). BPE then learns merges over THESE. We show it so the
    # full pre-tokenizer Sequence used in training isn't a black box.
    full = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=SCRIPT, behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    show(full, "Split + ByteLevel on 'भारत is':", "भारत is")
    print("  Each Devanagari character became 3 byte-stand-in symbols (it is 3 bytes),")
    print("  the Latin letters stayed 1 symbol each. THIS is the sequence BPE merges,")
    print("  and it is exactly why merging those 3-byte Devanagari runs into single")
    print("  tokens is what pulls Indic fertility down in Phase 5 onward.")
 
 
if __name__ == "__main__":
    main()
 