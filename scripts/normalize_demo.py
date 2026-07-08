"""
normalize_demo.py  ── Unicode is sneaky
=================================================
Goal of THIS file: no tokenizer, just experiments. We poke at Indic text at the
codepoint and byte level until three uncomfortable facts sink in:
 
  A. One thing you SEE (a glyph) can be several codepoints under the hood.
  B. The SAME word can arrive in two different byte sequences that look identical.
     Normalization collapses them to one canonical form.
  C. Invisible characters (ZWJ / ZWNJ) change the bytes without changing the picture.
 
Why it matters: fertility is (tokens / words). If your training text stores a word
one way and your evaluation text stores the SAME word another way, the tokenizer's
learned tokens won't line up with the eval word — and fertility silently inflates.
The fix is to normalize consistently. That's why, later, normalizers.NFC() goes
INSIDE the tokenizer, so the exact same rule fires at train time and eval time.
 
Run it:
    uv run normalize_demo.py
"""

# NFC = Normalization Form Composed : It tries to combine characters whenever Unicode provides a single precomposed character. 
# NFD = Normalization Form Decomposed : It breaks down the characters into their base characters and combining marks. 

import unicodedata as u
 
 
def dump(label: str, s: str) -> None:
    """Show a string three ways: how many characters, how many bytes, and the codepoints."""
    codepoints = [f"U+{ord(c):04X}" for c in s]
    print(f"  {label:<26} chars={len(s)}  bytes={len(s.encode('utf-8')):>2}  {codepoints}")


# --------------------------------------------------------------------------------------
print("=" * 70)
print("PART A · one glyph is not one character:  क्ष  (the conjunct 'kṣa')")
print("=" * 70)
# --------------------------------------------------------------------------------------
ksha = "क्ष"
dump("क्ष", ksha)
print("  codepoint names:")
for c in ksha:
    print(f"      U+{ord(c):04X}  {u.name(c)}")
# Surprise: क्ष is normalization-STABLE. NFC and NFD give the identical sequence.
print()
dump("NFC(क्ष)", u.normalize("NFC", ksha))
dump("NFD(क्ष)", u.normalize("NFD", ksha))
print(f"  NFC == NFD for क्ष ?  {u.normalize('NFC',ksha) == u.normalize('NFD',ksha)}")
print("  LESSON: this ONE glyph is THREE codepoints (letter + virama + letter),")
print("          9 bytes. And it happens to be the same under NFC and NFD.")
print("          You could not have guessed that — you checked. That is Phase 3.")


# --------------------------------------------------------------------------------------
print("=" * 70)
print("PART A · one glyph is not one character:  क्ष  (the conjunct 'kṣa')")
print("=" * 70)
# --------------------------------------------------------------------------------------
ksha = "क्ष"
dump("क्ष", ksha)
print("  codepoint names:")
for c in ksha:
    print(f"      U+{ord(c):04X}  {u.name(c)}")
# Surprise: क्ष is normalization-STABLE. NFC and NFD give the identical sequence.
print()
dump("NFC(क्ष)", u.normalize("NFC", ksha))
dump("NFD(क्ष)", u.normalize("NFD", ksha))
print(f"  NFC == NFD for क्ष ?  {u.normalize('NFC',ksha) == u.normalize('NFD',ksha)}")
print("  LESSON: this ONE glyph is THREE codepoints (letter + virama + letter),")
print("          9 bytes. And it happens to be the same under NFC and NFD.")
print("          You could not have guessed that — you checked. That is Phase 3.")
 
 
 
# --------------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART B · the SAME word, two encodings:  ज़  (the nukta letter 'za')")
print("=" * 70)
# --------------------------------------------------------------------------------------
# 'za' is extremely common in Hindi loanwords (ज़मीन 'land', अख़बार 'newspaper').
# It can be typed two completely different ways that render IDENTICALLY:
za_precomposed = "\u095B"            # 1 codepoint: a single "JA WITH NUKTA" character
za_decomposed  = "\u091C\u093C"      # 2 codepoints: plain JA + a combining NUKTA mark
print("  Both of these look like the exact same letter on screen:")
dump("precomposed  (U+095B)", za_precomposed)
dump("decomposed   (JA+NUKTA)", za_decomposed)
print(f"  Are the raw strings equal?  {za_precomposed == za_decomposed}   <- NO! different bytes")
print()
print("  Now normalize BOTH to NFC and watch them become identical:")
dump("NFC(precomposed)", u.normalize("NFC", za_precomposed))
dump("NFC(decomposed )", u.normalize("NFC", za_decomposed))
print(f"  Equal after NFC?  {u.normalize('NFC',za_precomposed) == u.normalize('NFC',za_decomposed)}   <- YES")
print("  LESSON: this is the whole reason we normalize. Wikipedia text is full of")
print("          both encodings. Un-normalized, the tokenizer thinks ज़मीन (typed one")
print("          way) and ज़मीन (typed the other) are DIFFERENT words -> different tokens")
print("          -> inflated fertility. NFC forces one canonical spelling.")
 


# --------------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART C · NFC and NFD really are different operations  (Latin makes it obvious)")
print("=" * 70)
# --------------------------------------------------------------------------------------
# In Devanagari, NFC and NFD often agree (composition is 'excluded' for nukta). Latin
# shows the contrast cleanly, so you understand the two forms are genuinely different.
cafe = "café"
dump("café  as typed", cafe)
dump("NFC(café)", u.normalize("NFC", cafe))   # é = one codepoint U+00E9
dump("NFD(café)", u.normalize("NFD", cafe))   # é = e + combining acute (two codepoints)
print("  LESSON: NFC prefers COMPOSED (fewer codepoints); NFD prefers DECOMPOSED (more).")
print("          Pick ONE and use it everywhere. We pick NFC across the whole project.")



# --------------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART D · the invisible gremlins:  ZWJ (U+200D) and ZWNJ (U+200C)")
print("=" * 70)
# --------------------------------------------------------------------------------------
plain = "क्ष"
with_zwj  = "क्ष\u200D"
with_zwnj = "क्ष\u200C"
dump("plain", plain)
dump("+ ZWJ  (U+200D)", with_zwj)
dump("+ ZWNJ (U+200C)", with_zwnj)
print(f"  ZWJ  is {u.name(chr(0x200D))}")
print(f"  ZWNJ is {u.name(chr(0x200C))}")
print("  These add bytes but are (nearly) invisible on screen. And note: NFC does NOT")
print("  remove them —")
dump("NFC(+ZWJ)", u.normalize("NFC", with_zwj))
print("  LESSON: joiners are a SEPARATE trap that normalization does not fix. That is why")
print("          the pre-tokenizer regex later KEEPS \\x{200C}\\x{200D} attached to the")
print("          word (inside each script's character class) instead of letting them")
print("          break off into stray one-byte tokens.")
 
# --------------------------------------------------------------------------------------
print("\n" + "=" * 70)
print("PART E · the failure, simulated (no tokenizer needed)")
print("=" * 70)
# --------------------------------------------------------------------------------------
# Pretend our 'vocabulary' learned the word ज़मीन in its PRECOMPOSED form during training,
# but the evaluation page happens to store the SAME word in its DECOMPOSED form.
train_word = "\u095B" + "मीन"              # precomposed za (U+095B) + मीन  -> as learned
eval_word  = "\u091C\u093C" + "मीन"        # JA + NUKTA + मीन  -> the same word, other encoding
 
vocab = { train_word }                     # the tokenizer 'knows' the training spelling
print(f"  vocab learned : {[f'U+{ord(c):04X}' for c in train_word]}")
print(f"  eval word is  : {[f'U+{ord(c):04X}' for c in eval_word]}")
print(f"  naive match (no normalize):  eval word in vocab?  {eval_word in vocab}   <- MISS -> falls apart")
 
vocab_n = { u.normalize('NFC', train_word) }
print(f"  with NFC on both:            eval word in vocab?  {u.normalize('NFC',eval_word) in vocab_n}   <- HIT")
print("\n  That MISS is exactly how fertility silently inflates. NFC everywhere fixes it,")
print("  which is why it belongs INSIDE the tokenizer — applied identically to every")
print("  piece of text, at train time and eval time, forever.")
 