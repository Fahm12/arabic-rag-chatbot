"""Arabic-aware text normalization and sentence segmentation.

Retrieval runs on *normalized* text; the original text is kept untouched for
display, so answers and citations still read naturally.

What normalization buys us for Arabic:
  * alef variants (ا / أ / إ / آ) collapse to one letter,
  * alef maqsura (ى) and ta marbuta (ة) collapse to their common forms,
  * harakat (tashkeel) and tatweel are removed,
  * Arabic-Indic digits are folded to ASCII digits,
so "الإجازات" matches "الاجازات" and "إجازة" matches "اجازه".
"""
from __future__ import annotations

import re
import unicodedata

_TATWEEL = "\u0640"
_HARAKAT = "\u064b-\u065f\u0670\u06d6-\u06ed"
_DIACRITICS_RE = re.compile("[" + _HARAKAT + "]")
_TATWEEL_RE = re.compile(_TATWEEL)
_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ی": "ي",
        "ة": "ه",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
    }
)
# Arabic punctuation sits inside the Arabic Unicode block, so it has to be
# removed explicitly; \w would keep "؟" glued to the last word.
_ARABIC_PUNCT_RE = re.compile("[\u061f\u060c\u061b\u06d4\u066a\u066b\u066c\u0640]")
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06ff]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")
# Sentence ends: Latin and Arabic punctuation, plus line breaks (bullets).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟۔…])\s+|\n+")

# Small Arabic stopword list: dropped from lexical scoring only, never from the
# text we show. Char n-grams keep these letters, so nothing is lost for recall.
STOPWORDS = frozenset(
    """من في على عن الى إلى مع هذا هذه ذلك تلك التي الذي الذين اللذين كان كانت يكون
    تكون هو هي هم هن انا أنا انت أنت نحن ما لا لم لن قد كل بعض اي أي او أو ثم كذلك
    كما بين عند منذ حتى غير سوف هناك هنالك اذا إذا فيه فيها به بها له لها لهم
    كام كم ايه اية هل هو هي ليه ليش ازاي ممكن ينفع عندي عايز عاوز اعرف يعني بتاع
    بتاعه حقه حقها قول قولي""".split()
)


def strip_diacritics(text: str) -> str:
    """Remove harakat and tatweel."""
    return _TATWEEL_RE.sub("", _DIACRITICS_RE.sub("", text))


def normalize_arabic(text: str) -> str:
    """Fold Arabic letter variants and digits. Keeps case and punctuation."""
    text = unicodedata.normalize("NFC", text)
    return strip_diacritics(text).translate(_CHAR_MAP)


def normalize_for_search(text: str) -> str:
    """Normalized, lowercased, punctuation-free text used by every scorer."""
    text = normalize_arabic(text).lower()
    text = _ARABIC_PUNCT_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


# --- light stemming ------------------------------------------------------
# Arabic is inflectional: "الإجازة" / "إجازة" / "إجازات" / "بإجازة" all mean the
# same thing to a reader and nothing to a word index. A light stemmer (the idea
# behind the well-known Light10 stemmer) strips the definite article and the
# common plural/possessive suffixes, but never shortens a word below 3 letters,
# so "بيت" stays "بيت" while "الإجازات" becomes "اجاز".
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "ب", "و", "ف", "ك", "ل")
_SUFFIXES = (
    "هما", "هم", "هن", "كما", "كم", "كن", "نا", "ها",
    "ات", "ون", "ين", "ان", "ه", "ي", "ا", "ت",
)


def light_stem(word: str) -> str:
    """Strip one prefix and one suffix from a normalized Arabic word."""
    if len(word) <= 3 or not re.search(r"[\u0600-\u06ff]", word):
        return word
    stem = word
    for prefix in _PREFIXES:
        if stem.startswith(prefix) and len(stem) - len(prefix) >= 3:
            stem = stem[len(prefix):]
            break
    for suffix in _SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            stem = stem[: -len(suffix)]
            break
    return stem


def tokenize(text: str, drop_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Split text into normalized word tokens (lightly stemmed by default)."""
    tokens = [t for t in normalize_for_search(text).split(" ") if t]
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        tokens = [light_stem(t) for t in tokens]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping Arabic and Latin terminators.

    Line breaks are boundaries too, which is what we want for bullet lists in
    the demo documents. A decimal number such as "3.5" is not split because the
    dot is not followed by whitespace.
    """
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text)]
    return [p for p in parts if p]


def fold_for_match(text: str) -> str:
    """Normalized string used for substring checks (e.g. answer grounding)."""
    return normalize_for_search(text)
