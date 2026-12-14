"""Extract simple fact slots from each sentence of a pair and compare them.

Extension 3 gives the classifier explicit comparison signals instead of relying
on one holistic encoding. This module is the symbolic half: it reads only the
two sentence strings, pulls out numbers, years, negation cues, modal cues and
names, and reports which slots disagree. It uses the standard library only.

    from fact_features import pair_features, feature_names
    pair_features("He left in 2019.", "He left in 2020.", ["typed", "agnostic"])

Feature families:

- ``typed``: one 0/1 flag per slot (number, year, negation, modality, name).
- ``agnostic``: the share of slots that disagree and an any-disagreement flag.
  These look the same whichever slot changed, so a model trained without date
  edits can still react to a changed year.

The token-alignment family (``align``) needs the encoder and lives in
``code/fact-model.py``.

Never pass dataset metadata (edit_type, semantic1, ...) to this module: the
features must come from ``sentence1`` and ``sentence2`` alone.
"""

import re
from collections import Counter

SLOTS = ["number", "year", "negation", "modality", "name"]
SYMBOLIC_FAMILIES = {
    "typed": [f"{slot}_mismatch" for slot in SLOTS],
    "agnostic": ["mismatch_share", "any_mismatch"],
}

UNITS = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {word: (index + 2) * 10 for index, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())}
SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000}
# "one" is usually a pronoun or determiner ("one of the"), so alone it is not a number.
AMBIGUOUS_ALONE = {"one"}

NEGATION = {"not", "no", "never", "none", "nobody", "nothing", "nowhere", "neither",
            "nor", "without", "cannot"}
MODALITY = {"possible", "possibly", "may", "might", "could", "perhaps", "maybe",
            "probably", "likely", "must", "should"}

TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[A-Za-z]+(?:'[A-Za-z]+)?")


def tokens(sentence):
    """Words and numerals. Hyphens split, so 'thirty-eight' gives two tokens."""
    return TOKEN.findall(sentence.replace("’", "'"))


def _numeral(token):
    text = token.replace(",", "")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.lstrip("0") or "0"


def numbers(words):
    """Multiset of numeric values as canonical strings; '38' == 'thirty-eight'."""
    found, index = [], 0
    while index < len(words):
        word = words[index].lower()
        if word[0].isdigit():
            value, index = _numeral(word), index + 1
            # "5 million" -> 5000000
            if index < len(words) and words[index].lower() in SCALES and "." not in value:
                value, index = str(int(value) * SCALES[words[index].lower()]), index + 1
            found.append(value)
            continue
        if word not in UNITS and word not in TENS:
            index += 1
            continue
        # Read one spelled-out number: [tens] [unit] [scale] ...
        start, total, current = index, 0, 0
        while index < len(words):
            word = words[index].lower()
            if word in TENS and current % 100 == 0:
                current += TENS[word]
            elif word in UNITS and (current % 100 == 0 or (current % 10 == 0 and current % 100 >= 20 and UNITS[word] < 10)):
                current += UNITS[word]
            elif word in SCALES and current:
                if word == "hundred":
                    current *= 100
                else:
                    total, current = total + current * SCALES[word], 0
            else:
                break
            index += 1
        if index - start == 1 and words[start].lower() in AMBIGUOUS_ALONE:
            continue
        found.append(str(total + current))
    return Counter(found)


def is_year(value):
    return value.isdigit() and len(value) == 4 and 1000 <= int(value) <= 2100


def extract(sentence):
    """Fact slots of one sentence."""
    words = tokens(sentence)
    lowered = [word.lower() for word in words]
    values = numbers(words)
    return {
        "number": Counter({v: n for v, n in values.items() if not is_year(v)}),
        "year": Counter({v: n for v, n in values.items() if is_year(v)}),
        "negation": sum(word in NEGATION or word.endswith("n't") for word in lowered),
        "modality": frozenset(lowered) & MODALITY,
        # Capitalized words after the first token; the first word is capitalized anyway.
        "name": frozenset(word.lower() for word in words[1:] if word[0].isupper()),
        "words": frozenset(lowered),
    }


def mismatches(sentence1, sentence2):
    """Which slots disagree between the two sentences, as {slot: bool}."""
    a, b = extract(sentence1), extract(sentence2)
    return {
        "number": a["number"] != b["number"],
        "year": a["year"] != b["year"],
        # An even number of negations on both sides, or odd on both, agrees.
        "negation": a["negation"] % 2 != b["negation"] % 2,
        "modality": a["modality"] != b["modality"],
        # A name counts as missing only if the other sentence lacks the word in any casing.
        "name": bool(a["name"] - b["words"]) or bool(b["name"] - a["words"]),
    }


def feature_names(families):
    names = []
    for family in families:
        names += SYMBOLIC_FAMILIES[family]
    return names


def pair_features(sentence1, sentence2, families):
    """Feature vector (list of floats) for the requested symbolic families."""
    flags = mismatches(sentence1, sentence2)
    values = []
    for family in families:
        if family == "typed":
            values += [float(flags[slot]) for slot in SLOTS]
        elif family == "agnostic":
            count = sum(flags.values())
            values += [count / len(SLOTS), float(count > 0)]
        else:
            raise ValueError(f"unknown symbolic feature family {family!r}")
    return values
