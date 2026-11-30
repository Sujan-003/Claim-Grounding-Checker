"""Text normalization, stemming, stopwords, and number/unit extraction.

Uses NLTK's Snowball/Porter stemmer with zero external corpus downloads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from nltk.stem import PorterStemmer, SnowballStemmer

# Standard English function words removed during lexical content-word matching.
# Deliberately includes negation words ("not", "no", "never", etc.) so Phase 3's
# guard-free lexical tier exhibits the classic negation-blindness failure mode
# that motivates explicit guards in Phase 6.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "down", "during", "each",
        "few", "for", "from", "further", "had", "has", "have", "having", "he",
        "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
        "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
        "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
        "yourself", "yourselves",
    }
)

NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "million": "1000000",
    "billion": "1000000000",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_NUM_UNIT_RE = re.compile(
    r"""
    (?P<prefix>₹|Rs\.?|\$|€|£)?\s*
    (?P<num>\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[-–]\s*\d+(?:,\d{3})*(?:\.\d+)?)?)
    \s*
    (?P<suffix>%|percent|pct|days?|hours?|hrs?|minutes?|mins?|seconds?|secs?|
               months?|years?|yrs?|weeks?|wks?|ms|mb|gb|tb|kb|kg|km|m|usd|inr|eur)?
    """,
    re.IGNORECASE | re.VERBOSE,
)
_WORD_NUM_RE = re.compile(
    r"\b(" + "|".join(NUMBER_WORDS.keys()) + r")\b(?:\s+([a-z%]+))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NumberMention:
    """Normalized representation of a numeric value and its unit."""

    raw: str
    normalized_value: str
    unit: str


def get_stemmer(name: str = "snowball") -> SnowballStemmer | PorterStemmer:
    """Return a zero-download NLTK stemmer instance."""
    if name == "porter":
        return PorterStemmer()
    return SnowballStemmer("english")


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric/hyphenated word tokens."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def content_stems(text: str, stemmer_name: str = "snowball") -> list[str]:
    """Tokenize text, remove stopwords, and stem remaining content words."""
    stemmer = get_stemmer(stemmer_name)
    tokens = tokenize(text)
    return [stemmer.stem(tok) for tok in tokens if tok not in STOPWORDS]


def _normalize_unit(prefix: str | None, suffix: str | None) -> str:
    if prefix:
        p = prefix.strip().lower().rstrip(".")
        if p in {"rs", "₹"}:
            return "inr"
        if p == "$":
            return "usd"
        if p == "€":
            return "eur"
        if p == "£":
            return "gbp"
        return p
    if suffix:
        s = suffix.strip().lower()
        aliases = {
            "%": "percent",
            "pct": "percent",
            "percent": "percent",
            "hr": "hour",
            "hrs": "hour",
            "hours": "hour",
            "min": "minute",
            "mins": "minute",
            "minutes": "minute",
            "sec": "second",
            "secs": "second",
            "seconds": "second",
            "days": "day",
            "weeks": "week",
            "wks": "week",
            "months": "month",
            "years": "year",
            "yrs": "year",
        }
        return aliases.get(s, s.rstrip("s") if len(s) > 3 and s.endswith("s") else s)
    return ""


def extract_numbers_and_units(text: str) -> list[NumberMention]:
    """Parse digits, comma-separated numbers, ranges, currencies, percentages, and number words."""
    mentions: list[NumberMention] = []
    for match in _NUM_UNIT_RE.finditer(text):
        raw_num = match.group("num")
        norm_num = re.sub(r"\s*[-–]\s*", "-", raw_num.replace(",", ""))
        unit = _normalize_unit(match.group("prefix"), match.group("suffix"))
        mentions.append(NumberMention(raw=match.group(0).strip(), normalized_value=norm_num, unit=unit))

    for match in _WORD_NUM_RE.finditer(text):
        word = match.group(1).lower()
        trailing = match.group(2)
        unit = _normalize_unit(None, trailing) if trailing and trailing.lower() in {
            "percent", "days", "day", "hours", "hour", "minutes", "minute",
            "months", "month", "years", "year", "weeks", "week",
        } else ""
        mentions.append(
            NumberMention(raw=match.group(0).strip(), normalized_value=NUMBER_WORDS[word], unit=unit)
        )

    return mentions
