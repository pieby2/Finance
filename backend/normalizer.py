"""Sub-10ms Context-Gated Financial Text Normalizer and Indian ITN post-processor."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from typing import Iterable

from metaphone import doublemetaphone
from rapidfuzz import fuzz

from backend.lexicon import (
    ALIAS_TO_CANONICAL,
    LEXICON_ENTRIES,
    PHONETIC_INDEX,
    STRICT_CONTEXT_TERMS,
    STRONG_FINANCIAL_ANCHORS,
)


@dataclass(frozen=True)
class NormalizationCorrection:
    """Single normalization change applied to an utterance."""

    source: str
    target: str
    rule: str


@dataclass(frozen=True)
class NormalizationResult:
    """Output of financial text normalization with latency telemetry."""

    raw_text: str
    normalized_text: str
    corrections: list[dict[str, str]]
    post_process_ms: float


# Common English & financial prose words that must never be fuzzily overwritten
# (prevents e.g. "rose" -> "ROCE", "costs" -> "CASA", or "card" -> "CAGR").
PROTECTED_ENGLISH_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "as", "at", "by", "for", "from", "in",
    "into", "near", "of", "on", "out", "over", "per", "than", "that", "this",
    "through", "to", "up", "while", "with", "across", "among", "despite", "held",
    "stood", "rose", "fell", "grew", "reported", "expanded", "guided", "funded",
    "impacted", "compressing", "compressed", "outperformed", "compare", "improved",
    "steady", "lower", "better", "strong", "largely", "rather", "week", "year",
    "years", "month", "months", "day", "days", "quarter", "quarters", "ratio",
    "ratios", "margin", "margins", "cost", "costs", "debt", "raw", "material",
    "operating", "leverage", "standalone", "consolidated", "management",
    "internal", "accruals", "revenue", "profit", "growth", "outflows", "inflows",
    "traction", "commentary", "valuations", "valuation", "multiples", "multiple",
    "mid", "cap", "mid-cap", "lenders", "lender", "bank", "banks", "technologies",
    "tech", "finserv", "percent", "basis", "points", "point", "crore", "crores",
    "lakh", "lakhs", "rupee", "rupees", "call", "coffee", "water", "before",
    "after", "during", "back", "great", "good", "high", "low", "new", "old",
    "card", "cards", "credit", "debit", "name", "row", "rate", "rates", "data",
    "date", "part", "past", "path", "plan", "core", "case", "care", "term",
    "terms", "deal", "real", "bear", "bull", "bond", "fund", "funds", "cash",
    "loan", "loans", "news", "team", "area", "base", "book", "drop", "fall",
    "feel", "firm", "form", "full", "gain", "goal", "half", "hand", "head",
    "help", "hold", "home", "hour", "idea", "item", "keep", "kind", "last",
    "late", "lead", "less", "life", "line", "link", "list", "live", "long",
    "look", "loss", "made", "main", "make", "many", "mark", "mean", "meet",
    "mind", "more", "most", "move", "much", "must", "need", "next", "note",
    "open", "page", "paid", "pair", "park", "pass", "peak", "pick", "play",
    "plus", "poor", "port", "post", "push", "puts", "quit", "race", "read",
    "rest", "rich", "ride", "ring", "rise", "risk", "road", "role", "room",
    "rule", "safe", "said", "sale", "same", "save", "seat", "seek", "seem",
    "sell", "send", "sent", "sets", "ship", "shop", "show", "side", "sign",
    "site", "size", "slow", "sold", "some", "soon", "sort", "spot", "star",
    "stay", "step", "stop", "such", "suit", "sure", "take", "talk", "task",
    "tell", "tend", "test", "text", "them", "then", "they", "thin", "thus",
    "told", "tone", "took", "tool", "tops", "turn", "type", "unit", "upon",
    "used", "user", "vast", "very", "view", "vote", "wait", "walk", "wall",
    "want", "warn", "wash", "ways", "wear", "well", "went", "were", "west",
    "what", "when", "whom", "wide", "wife", "will", "wind", "wing", "wire",
    "wise", "wish", "word", "wore", "worn", "yard", "yeah", "your", "zero",
    "zone", "rain", "luck",
})

# High-confidence canonical targets eligible for phonetic/fuzzy rescue
FUZZY_ELIGIBLE_TARGETS: frozenset[str] = frozenset({
    "EBITDA", "PAT", "PBT", "NIM", "GNPA", "NNPA", "ROCE", "ROE", "CASA",
    "AUM", "ARPU", "CAPEX", "OPEX", "EPS", "CAGR", "YoY", "QoQ", "bps",
    "SEBI", "RBI", "NBFC", "NSE", "BSE", "FII", "DII", "Sensex", "TCS",
    "Infosys", "KPIT",
})

_NON_MONETARY_UNIT_FOLLOWERS = frozenset({
    "shares", "share", "users", "user", "subscribers", "subscriber",
    "customers", "customer", "units", "unit", "accounts", "account",
    "people", "employees", "vehicles", "tons", "tonnes",
})

_ONES = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000}
_NUM_WORDS = set(_ONES) | set(_TENS) | set(_SCALES) | {"point", "and"}
_PURE_NUM_WORDS = set(_ONES) | set(_TENS) | set(_SCALES)

_UNIT_FOLLOWERS = frozenset({
    "percent", "%", "bps", "bips", "basis", "crore", "crores", "crow", "crows",
    "lakh", "lakhs", "lack", "lacks", "rupee", "rupees", "rs", "inr",
})
_PREFIX_TRIGGERS = frozenset({"rupee", "rupees", "rs", "inr", "fy", "q", "quarter", "h"})

# Compiled deterministic regex rules (ordered carefully from most specific to general)
_DETERMINISTIC_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bwhy\s+(?:oh|or|a)\s+why\b", re.IGNORECASE), "YoY", "phrase_alias"),
    (re.compile(r"\by\s*[,.-]?\s*o\s*[,.-]?\s*y\b", re.IGNORECASE), "YoY", "acronym_join"),
    (re.compile(r"\byo\s+y\b|\by\s+oy\b", re.IGNORECASE), "YoY", "acronym_join"),
    (re.compile(r"\byoy\b", re.IGNORECASE), "YoY", "canonical_case"),
    (re.compile(r"\b(?:queue|cue)\s+(?:oh|or|a)\s+(?:queue|cue)\b", re.IGNORECASE), "QoQ", "phrase_alias"),
    (re.compile(r"\bq\s*[,.-]?\s*o\s*[,.-]?\s*q\b", re.IGNORECASE), "QoQ", "acronym_join"),
    (re.compile(r"\bq\s+(?:on|or)\s+q\b", re.IGNORECASE), "QoQ", "phrase_alias"),
    (re.compile(r"\bqoq\b", re.IGNORECASE), "QoQ", "canonical_case"),
    (re.compile(r"\bb\.?\s*p\.?\s*s\.?\b", re.IGNORECASE), "bps", "acronym_join"),
    (re.compile(r"(?<=\d)\s+basis\s+points?\b", re.IGNORECASE), " bps", "unit_itn"),
    (re.compile(r"(?<=\d)\s+beats(?=\s+(?:yoy|qoq|expansion|compression|margin|nim|to|on|in|by))\b", re.IGNORECASE), " bps", "phonetic_alias"),
    (re.compile(r"\bbips\b", re.IGNORECASE), "bps", "phonetic_alias"),
    # Fiscal periods (including joined Q3FY26 -> Q3 FY26)
    (re.compile(r"\b(q\s*[1-4])\s*(fy\s*(?:20)?(?:2[0-9]|30))\b", re.IGNORECASE), r"\1 \2", "period_split"),
    (re.compile(r"\b(?:fiscal|financial)\s+year\s*(?:20)?(2[0-9]|30)\b", re.IGNORECASE), r"FY\1", "period_itn"),
    (re.compile(r"\bf\.?\s*y\.?\s*(?:20)?(2[0-9]|30)\b", re.IGNORECASE), r"FY\1", "period_itn"),
    (re.compile(r"\b(?:q|quarter)\s*[-.]?\s*([1-4])\b", re.IGNORECASE), r"Q\1", "period_itn"),
    (re.compile(r"\b(?:queue|cue)\s+([1-4])(?=\s+(?:fy|f\.?y\.?|pat|pbt|nim|ebitda|results?|numbers?|earnings?))", re.IGNORECASE), r"Q\1", "period_itn"),
    (re.compile(r"\bh\s*[-.]?\s*([12])(?=\s+(?:fy|f\.?y\.?|pat|ebitda|revenue|results?))", re.IGNORECASE), r"H\1", "period_itn"),
    (re.compile(r"\b(?:9|nine)\s*m(?=\s+(?:fy|f\.?y\.?|pat|ebitda|revenue|results?))", re.IGNORECASE), "9M", "period_itn"),
    # Multi-word ratios and entities
    (re.compile(r"\broce\s*[-,\s]+\s*v\s*[-/\s]+(?:bye|by|to)?\s*[-]?\s*(?:ebitda|bitda|bipda)\b", re.IGNORECASE), "ROCE, EV/EBITDA", "ratio_itn"),
    (re.compile(r"\be\.?\s*v\.?\s*(?:/|,|\s+by|\s+to|\s+)\s*(?:e\.?\s*b\.?\s*i\.?\s*t\.?\s*d\.?\s*a\.?|ebitda|ebita|ebidta|bipda|bitda|a\s+bit\s+of)\b", re.IGNORECASE), "EV/EBITDA", "ratio_itn"),
    (re.compile(r"\bp\s*(?:/|by)\s*e\b", re.IGNORECASE), "P/E", "ratio_itn"),
    (re.compile(r"\b(\d+(?:\.\d+)?x)\s+p\.?\s*e\.?\b", re.IGNORECASE), r"\1 P/E", "ratio_itn"),
    (re.compile(r"\bpee(?=\s+(?:multiples?|ratios?|valuations?|compression))\b", re.IGNORECASE), "P/E", "ratio_itn"),
    (re.compile(r"\bp\.?\s*e\.?(?=\s+(?:of\s+\d|is|was|at|stands?|multiples?|ratios?|valuations?|compression))", re.IGNORECASE), "P/E", "ratio_itn"),
    (re.compile(r"\b(?:cap|k)\s*[- ]\s*(?:ex|x|pex|px)\b", re.IGNORECASE), "CAPEX", "acronym_join"),
    (re.compile(r"\bo\s+p\s+e\s+x\b|\bop\s*[- ]\s*(?:ex|x)\b", re.IGNORECASE), "OPEX", "acronym_join"),
    (re.compile(r"\be\s+p\s+s\b", re.IGNORECASE), "EPS", "acronym_join"),
    (re.compile(r"\bp\s+b\s+t\b", re.IGNORECASE), "PBT", "acronym_join"),
    (re.compile(r"\brevenue\s*[- ]\s*(?:kager|kagr|cagr)\b", re.IGNORECASE), "revenue CAGR", "phrase_alias"),
    (re.compile(r"\be\s+bit\s+da\b", re.IGNORECASE), "EBITDA", "acronym_join"),
    (re.compile(r"\bg\s+n\s+p\s+a\b", re.IGNORECASE), "GNPA", "acronym_join"),
    (re.compile(r"\bn\s+n\s+p\s+a\b", re.IGNORECASE), "NNPA", "acronym_join"),
    (re.compile(r"\br\s+o\s+c\s+e\b", re.IGNORECASE), "ROCE", "acronym_join"),
    (re.compile(r"\br\s+o\s+e\b", re.IGNORECASE), "ROE", "acronym_join"),
    (re.compile(r"\bc\s+a\s+g\s+r\b", re.IGNORECASE), "CAGR", "acronym_join"),
    (re.compile(r"\ba\s+r\s+p\s+u\b", re.IGNORECASE), "ARPU", "acronym_join"),
    (re.compile(r"\barp\s+euros\b", re.IGNORECASE), "ARPU rose", "phonetic_phrase"),
    (re.compile(r"\b(FY2[0-9]|FY30|Q[1-4]|reported)(,?)\s+(?:at|ad)\s+of(?=\s+(?:₹|rupees?|rupes|rs\.?|\d))", re.IGNORECASE), r"\1\2 PAT of", "context_phrase"),
    (re.compile(r"\bn\s+b\s+f\s+c\b", re.IGNORECASE), "NBFC", "acronym_join"),
    (re.compile(r"\bf\s+i\s+(?:i|eyes)\b", re.IGNORECASE), "FII", "acronym_join"),
    (re.compile(r"\bd\s+i\s+(?:i|eyes)\b", re.IGNORECASE), "DII", "acronym_join"),
    (re.compile(r"\bm\s*&\s*m\s*&\s*l\s*&\s*t\b", re.IGNORECASE), "M&M and L&T", "entity_itn"),
    (re.compile(r"\bl\s*(?:&|and|n)\s*t\b", re.IGNORECASE), "L&T", "entity_itn"),
    (re.compile(r"\bm\s*(?:&|n)\s*m\b(?!['’]s)", re.IGNORECASE), "M&M", "entity_itn"),
    (re.compile(r"(?<=\bat\s)m\s+and\s+m\b(?!['’]s)", re.IGNORECASE), "M&M", "entity_itn"),
    (re.compile(r"\bm\s+and\s+m(?=\s+and\s+(?:l&t|l\s+and\s+t|bajaj|trent|dixon))\b", re.IGNORECASE), "M&M", "entity_itn"),
    (re.compile(r"\bnifty\s*(?:50|fifty)\b", re.IGNORECASE), "Nifty 50", "entity_itn"),
    (re.compile(r"\bh\s*\.?\s*d\s*\.?\s*f\s*\.?\s*c\s+bank\b", re.IGNORECASE), "HDFC Bank", "entity_itn"),
    (re.compile(r"\bi\s*\.?\s*c\s*\.?\s*i\s*\.?\s*c\s*\.?\s*i\s+bank\b", re.IGNORECASE), "ICICI Bank", "entity_itn"),
    (re.compile(r"\bbajat?\s+fin\s*(?:serv|serve|surf|ser)\b", re.IGNORECASE), "Bajaj Finserv", "entity_itn"),
    (re.compile(r"\b(?:dixon|dickson)\s+tech\b", re.IGNORECASE), "Dixon Tech", "entity_itn"),
    (re.compile(r"\bk\s*\.?\s*p\s*\.?\s*i\s*\.?\s*t\s+technologies\b", re.IGNORECASE), "KPIT Technologies", "entity_itn"),
    (re.compile(r"\bktit\s+technologies\b", re.IGNORECASE), "KPIT Technologies", "entity_itn"),
    (re.compile(r"\bk\s*p\s*i\s*t\b", re.IGNORECASE), "KPIT", "entity_itn"),
    (re.compile(r"\b(?:t\s+c\s+s|tcs)\b", re.IGNORECASE), "TCS", "entity_itn"),
    (re.compile(r"\bin\s*forces\b|\binfosys\b", re.IGNORECASE), "Infosys", "entity_itn"),
    (re.compile(r"\b(?:sen|cen)\s*sex\b", re.IGNORECASE), "Sensex", "entity_itn"),
    (re.compile(r"\br\s*b\s*i\b", re.IGNORECASE), "RBI", "entity_itn"),
    (re.compile(r"\bs\s*e\s*b\s*i\b", re.IGNORECASE), "SEBI", "entity_itn"),
    (re.compile(r"\bsemi(?=\s+(?:and\s+rbi|circular|order|guidelines|norms?|regulations?))\b", re.IGNORECASE), "SEBI", "entity_itn"),
    (re.compile(r"\bout\s+performed\b", re.IGNORECASE), "outperformed", "phrase_alias"),
    (re.compile(r"\bstand\s+alone\b", re.IGNORECASE), "standalone", "phrase_alias"),
    (re.compile(r"\b(?:3|three)\s*[-\s]?\s*year(?=\s+(?:revenue|cagr|growth|eps|pat))", re.IGNORECASE), "3-year", "period_itn"),
)


def format_indian_number(num_str: str) -> str:
    """Format an integer or decimal string using Indian 3-2-2 comma grouping (e.g. 125000 -> 1,25,000)."""
    clean = num_str.replace(",", "").strip()
    if "." in clean:
        int_part, dec_part = clean.split(".", 1)
    else:
        int_part, dec_part = clean, None

    if not int_part.isdigit() or len(int_part) <= 3:
        formatted = int_part
    else:
        last_three = int_part[-3:]
        rest = int_part[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last_three

    return f"{formatted}.{dec_part}" if dec_part is not None else formatted


def _parse_spoken_integer(words: list[str]) -> int | None:
    """Parse spoken English integer phrases like 'sixteen thousand seven hundred thirty five' or 'twenty four hundred'."""
    filtered = [w for w in words if w != "and"]
    if not filtered:
        return None
    total = 0
    current = 0
    for word in filtered:
        if word in _ONES:
            current += _ONES[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(1, current) * 100
        elif word == "thousand":
            total += max(1, current) * 1000
            current = 0
        else:
            return None
    return total + current


def _convert_spoken_number_tokens(words: list[str]) -> str | None:
    """Convert a list of spoken number tokens (including 'point' decimals) into digits."""
    if "point" in words:
        idx = words.index("point")
        left = words[:idx]
        right = words[idx + 1 :]
        if not left or not right or "point" in right:
            return None
        int_val = _parse_spoken_integer(left)
        if int_val is None:
            return None
        dec_digits: list[str] = []
        for w in right:
            if w in _ONES and _ONES[w] < 10:
                dec_digits.append(str(_ONES[w]))
            elif w in _TENS or (w in _ONES and _ONES[w] >= 10):
                val = _TENS.get(w, _ONES.get(w))
                dec_digits.append(str(val))
            else:
                return None
        return f"{int_val}.{''.join(dec_digits)}"

    val = _parse_spoken_integer(words)
    return str(val) if val is not None else None


def _normalize_spoken_numbers(text: str, corrections: list[dict[str, str]]) -> str:
    """Convert spoken number sequences to digits when contextually numeric or unit-adjacent."""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        raw_tok = tokens[i]
        bare = re.sub(r"^[^\w]+|[^\w]+$", "", raw_tok).lower()
        if bare not in _PURE_NUM_WORDS:
            out.append(raw_tok)
            i += 1
            continue

        # Collect maximal span of number words (preserving trailing punctuation on final token)
        j = i
        span_words: list[str] = []
        trailing_punct = ""
        leading_punct = ""
        while j < len(tokens):
            tok = tokens[j]
            m = re.match(r"^([^\w]*)([\w'-]+)([^\w]*)$", tok)
            if not m:
                break
            lp, core, rp = m.group(1), m.group(2).lower(), m.group(3)
            if j == i:
                leading_punct = lp
            elif lp:
                break
            if core not in _NUM_WORDS:
                break
            # Do not start or end a span with "and" or "point"
            if core in {"and", "point"} and j == i:
                break
            span_words.append(core)
            trailing_punct = rp
            j += 1
            if rp:  # stop at punctuation boundary
                break

        while span_words and span_words[-1] in {"and", "point"}:
            span_words.pop()
            j -= 1
            trailing_punct = ""

        if not span_words:
            out.append(raw_tok)
            i += 1
            continue

        next_bare = re.sub(r"[^\w%]", "", tokens[j]).lower() if j < len(tokens) else ""
        prev_bare = re.sub(r"[^\w]", "", out[-1]).lower() if out else ""
        is_compound = len(span_words) >= 2 and any(
            w in _SCALES or w in _TENS or w == "point" for w in span_words
        )
        has_unit_neighbor = next_bare in _UNIT_FOLLOWERS or prev_bare in _PREFIX_TRIGGERS
        is_three_year = (
            span_words == ["three"]
            and next_bare in {"year", "years"}
            and j + 1 < len(tokens)
            and re.sub(r"[^\w]", "", tokens[j + 1]).lower() in {"revenue", "cagr", "growth"}
        )

        if is_compound or has_unit_neighbor or is_three_year:
            converted = _convert_spoken_number_tokens(span_words)
            if converted is not None:
                original_span = " ".join(tokens[i:j])
                replacement = f"{leading_punct}{converted}{trailing_punct}"
                if original_span.lower() != replacement.lower():
                    corrections.append({
                        "source": original_span,
                        "target": replacement,
                        "rule": "spoken_number_itn",
                    })
                out.append(replacement)
                i = j
                continue

        out.append(raw_tok)
        i += 1

    return " ".join(out)


def _strip_punct(token: str) -> tuple[str, str, str]:
    m = re.match(r"^([^\w₹%]*)(.*?)([^\w₹%]*)$", token)
    if not m:
        return "", token, ""
    return m.group(1), m.group(2), m.group(3)


def _is_anchor_at(clean_tokens: list[str], idx: int) -> tuple[bool, bool]:
    """Return (is_any_anchor, is_strong_domain_anchor) for token at idx."""
    tok = clean_tokens[idx]
    if tok in STRONG_FINANCIAL_ANCHORS or tok.startswith("₹"):
        return True, True
    if re.fullmatch(r"(?:fy\d{2}|q[1-4]|h[12]|9m)", tok):
        return True, True
    if tok.endswith("%") and any(ch.isdigit() for ch in tok):
        return True, False
    if tok == "percent" and idx > 0 and re.fullmatch(r"\d+(?:,\d+)*(?:\.\d+)?", clean_tokens[idx - 1]):
        return True, False
    return False, False


def _has_financial_context(
    clean_tokens: list[str],
    start_idx: int,
    end_idx: int,
    window: int = 6,
    require_strong: bool = False,
) -> bool:
    """Return True if financial context exists near [start_idx, end_idx]."""
    left = max(0, start_idx - window)
    right = min(len(clean_tokens), end_idx + window + 1)
    window_any = 0
    window_strong = 0
    for idx in range(left, right):
        if start_idx <= idx <= end_idx:
            continue
        is_any, is_strong = _is_anchor_at(clean_tokens, idx)
        if is_any:
            window_any += 1
        if is_strong:
            window_strong += 1

    if require_strong:
        if window_strong >= 1 or window_any >= 2:
            return True
    elif window_any >= 1:
        return True

    # Sentence-wide corroboration when >= 2 anchors appear elsewhere in the utterance
    utterance_any = 0
    utterance_strong = 0
    for idx in range(len(clean_tokens)):
        if start_idx <= idx <= end_idx:
            continue
        is_any, is_strong = _is_anchor_at(clean_tokens, idx)
        if is_any:
            utterance_any += 1
        if is_strong:
            utterance_strong += 1

    if require_strong:
        return utterance_strong >= 2 or (utterance_strong >= 1 and utterance_any >= 2)
    return utterance_any >= 2


def _best_phonetic_or_fuzzy_match(word: str) -> tuple[str, str] | None:
    """Find best canonical financial match using Double Metaphone + RapidFuzz."""
    if len(word) < 3 or word in PROTECTED_ENGLISH_WORDS or word.isdigit():
        return None
    # Skip words containing digits like "2026" or "3.43%"
    if any(ch.isdigit() for ch in word):
        return None

    p1, p2 = doublemetaphone(word)
    best_target: str | None = None
    best_score = 0.0
    best_rule = ""

    # 1) Check pre-indexed Double Metaphone buckets first
    for code in (p1, p2):
        if not code:
            continue
        for cand, canonical in PHONETIC_INDEX.get(code, ()):
            if canonical not in FUZZY_ELIGIBLE_TARGETS:
                continue
            score = fuzz.ratio(word, cand)
            if score >= 65 and abs(len(word) - len(cand)) <= 2 and score > best_score:
                best_score = score
                best_target = canonical
                best_rule = "phonetic_metaphone"

    if best_target is not None:
        return best_target, best_rule

    # 2) Tight fuzzy fallback for articulatory substitutions (e.g. gmpa -> gnpa, nmpa -> nnpa)
    if len(word) >= 4:
        for entry in LEXICON_ENTRIES:
            if entry.canonical not in FUZZY_ELIGIBLE_TARGETS:
                continue
            cand = entry.canonical.lower()
            if len(cand) < 4 or abs(len(word) - len(cand)) > 1:
                continue
            # Require shared first character to prevent wild false positives
            if word[0] != cand[0]:
                continue
            score = fuzz.ratio(word, cand)
            if score >= 80 and score > best_score:
                best_score = score
                best_target = entry.canonical
                best_rule = "fuzzy_ratio"

    if best_target is not None:
        return best_target, best_rule
    return None


def _apply_context_gated_lexicon(text: str, corrections: list[dict[str, str]]) -> str:
    """Apply trigram, bigram, and unigram context-gated phonetic/alias replacements."""
    tokens = text.split()
    if not tokens:
        return text

    parts = [_strip_punct(t) for t in tokens]
    clean_tokens = [core.lower() for _, core, _ in parts]

    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        matched = False

        # Try 4-gram, 3-gram, and 2-gram phrase aliases (e.g. "o p e x", "a bit of", "hdfc bank")
        for span_len in (4, 3, 2):
            if i + span_len > n:
                continue
            # Do not span across internal sentence/clause punctuation
            if any(parts[k][2] for k in range(i, i + span_len - 1)):
                continue
            phrase = " ".join(clean_tokens[i : i + span_len])
            if phrase in ALIAS_TO_CANONICAL:
                canonical, req_ctx = ALIAS_TO_CANONICAL[phrase]
                strict = phrase in STRICT_CONTEXT_TERMS
                # Guard "a bit of" / "bit of" against ordinary English collocations even in banking prose
                if phrase in {"a bit of", "bit of", "a bitter"}:
                    next_tok = clean_tokens[i + span_len] if i + span_len < n else ""
                    if next_tok not in {
                        "margin", "margins", "growth", "multiple", "multiples",
                        "rose", "fell", "grew", "expanded", "compressed", "stood",
                    }:
                        continue
                ctx_ok = _has_financial_context(
                    clean_tokens, i, i + span_len - 1, require_strong=strict
                )
                if (not req_ctx and not strict) or ctx_ok:
                    lead = parts[i][0]
                    trail = parts[i + span_len - 1][2]
                    orig = " ".join(tokens[i : i + span_len])
                    rep = f"{lead}{canonical}{trail}"
                    if orig != rep:
                        corrections.append({
                            "source": orig,
                            "target": rep,
                            "rule": "context_phrase" if req_ctx or strict else "lexicon_phrase",
                        })
                    out.append(rep)
                    i += span_len
                    matched = True
                    break

        if matched:
            continue

        lead, core, trail = parts[i]
        word = core.lower()

        # Handle slash compounds like "ev/ebitda" or "ev/a"
        if "/" in word and word not in {"p/e", "ev/ebitda"}:
            sub_parts = core.split("/")
            if len(sub_parts) == 2 and sub_parts[0].lower() == "ev":
                right_match = ALIAS_TO_CANONICAL.get(sub_parts[1].lower())
                if (right_match and right_match[0] == "EBITDA") or _best_phonetic_or_fuzzy_match(sub_parts[1].lower()) == ("EBITDA", "phonetic_metaphone"):
                    rep = f"{lead}EV/EBITDA{trail}"
                    corrections.append({"source": tokens[i], "target": rep, "rule": "ratio_itn"})
                    out.append(rep)
                    i += 1
                    continue

        # Guard protected English words before unigram alias or fuzzy rewriting
        if word in PROTECTED_ENGLISH_WORDS:
            out.append(tokens[i])
            i += 1
            continue

        # Unigram exact alias lookup
        if word in ALIAS_TO_CANONICAL:
            canonical, req_ctx = ALIAS_TO_CANONICAL[word]
            strict = word in STRICT_CONTEXT_TERMS
            ctx_ok = _has_financial_context(clean_tokens, i, i, require_strong=strict)
            if (not req_ctx and not strict) or ctx_ok:
                rep = f"{lead}{canonical}{trail}"
                if tokens[i] != rep:
                    corrections.append({
                        "source": tokens[i],
                        "target": rep,
                        "rule": "context_alias" if (req_ctx or strict) else "lexicon_alias",
                    })
                out.append(rep)
                i += 1
                continue

        # Context-gated phonetic + fuzzy lookup
        if _has_financial_context(clean_tokens, i, i, require_strong=False):
            pf = _best_phonetic_or_fuzzy_match(word)
            if pf is not None:
                canonical, rule = pf
                rep = f"{lead}{canonical}{trail}"
                if tokens[i] != rep:
                    corrections.append({
                        "source": tokens[i],
                        "target": rep,
                        "rule": rule,
                    })
                out.append(rep)
                i += 1
                continue

        out.append(tokens[i])
        i += 1

    return " ".join(out)


def _apply_indian_itn(text: str, corrections: list[dict[str, str]]) -> str:
    """Format Indian currency (₹), crore/lakh units, Indian comma grouping, and percentages."""

    def _record_sub(pattern: re.Pattern[str], repl_fn, current: str) -> str:
        def _wrapped(match: re.Match[str]) -> str:
            orig = match.group(0)
            new = repl_fn(match)
            if new != orig:
                corrections.append({"source": orig, "target": new, "rule": "indian_itn"})
            return new

        return pattern.sub(_wrapped, current)

    # 1. Explicit currency + optional crore/lakh: "rupees 16735 crore", "₹16735 crore", "rs. 245"
    pat_explicit_curr = re.compile(
        r"(?:₹\s*|(?i:\brupees?|\brupes|\brs\.?|\binr)\s*)(\d+(?:,\d+)*(?:\.\d+)?)(?:\s+(?i:(crow|crows|crores|crore|cr\.?|lack|lacks|lakhs|lakh)))?\b"
    )

    def _repl_explicit_curr(m: re.Match[str]) -> str:
        num = format_indian_number(m.group(1))
        unit_raw = (m.group(2) or "").lower().rstrip(".")
        if unit_raw in {"crow", "crows", "crores", "crore", "cr"}:
            return f"₹{num} crore"
        if unit_raw in {"lack", "lacks", "lakhs", "lakh"}:
            return f"₹{num} lakh"
        return f"₹{num}"

    text = _record_sub(pat_explicit_curr, _repl_explicit_curr, text)

    # 2. Trailing currency: "245 rupees" -> "₹245"
    pat_trailing_curr = re.compile(r"(?<![₹\d,.])\b(\d+(?:,\d+)*(?:\.\d+)?)\s+(?:rupees?|rupes|rs\.?|inr)\b", re.IGNORECASE)
    text = _record_sub(pat_trailing_curr, lambda m: f"₹{format_indian_number(m.group(1))}", text)

    # 3. Implicit currency before crore/lakh: "1250 crow" -> "₹1,250 crore"
    # Guard: do not prepend ₹ if already formatted or followed by non-monetary count nouns
    pat_implicit_unit = re.compile(
        r"(?<![₹\d,.])\b(\d+(?:,\d+)*(?:\.\d+)?)\s+(crow|crows|crores|crore|cr\.?|lack|lacks|lakhs|lakh)\b(?:\s+([A-Za-z]+))?",
        re.IGNORECASE,
    )

    def _repl_implicit_unit(m: re.Match[str]) -> str:
        num = format_indian_number(m.group(1))
        unit_raw = m.group(2).lower().rstrip(".")
        follower = m.group(3)
        unit = "crore" if unit_raw in {"crow", "crows", "crores", "crore", "cr"} else "lakh"
        if follower and follower.lower() in _NON_MONETARY_UNIT_FOLLOWERS:
            return f"{num} {unit} {follower}"
        suffix = f" {follower}" if follower else ""
        return f"₹{num} {unit}{suffix}"

    text = _record_sub(pat_implicit_unit, _repl_implicit_unit, text)

    # 4. Percentages: "11.5 percent" / "1,200 percent" / "38 %" -> "11.5%" / "1,200%" / "38%"
    pat_pct = re.compile(r"(?<![\d,.])\b(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:percent|%)", re.IGNORECASE)
    text = _record_sub(pat_pct, lambda m: f"{m.group(1)}%", text)

    # 5. Clean accidental double currency symbols or whitespace issues
    text = re.sub(r"₹\s*₹+", "₹", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def normalize_financial_text(raw_text: str) -> NormalizationResult:
    """Normalize ASR transcript text using deterministic aliases, context-gated phonetics, and Indian ITN."""
    t0 = time.perf_counter_ns()
    if not raw_text or not raw_text.strip():
        return NormalizationResult(
            raw_text=raw_text or "",
            normalized_text="",
            corrections=[],
            post_process_ms=0.0,
        )

    corrections: list[dict[str, str]] = []
    text = " ".join(raw_text.strip().split())

    # Stage 0: Targeted spoken number conversion
    text = _normalize_spoken_numbers(text, corrections)

    # Stage 1: Deterministic financial phrase and acronym patterns
    for pattern, replacement, rule in _DETERMINISTIC_PATTERNS:
        def _sub_fn(m: re.Match[str], repl: str = replacement, rname: str = rule) -> str:
            orig = m.group(0)
            new = m.expand(repl)
            if new != orig:
                corrections.append({"source": orig, "target": new, "rule": rname})
            return new

        text = pattern.sub(_sub_fn, text)

    # Stage 2: Context-gated lexicon + Double Metaphone + fuzzy matching
    text = _apply_context_gated_lexicon(text, corrections)

    # Stage 3: Indian ITN (₹, crore/lakh, Indian comma grouping, percentages)
    text = _apply_indian_itn(text, corrections)

    # Ensure first character is capitalized if it starts with lowercase letter (preserving 'bps' if utterance starts with it? No, sentence start capitalized unless already uppercase)
    if text and text[0].islower() and not text.startswith("bps "):
        text = text[0].upper() + text[1:]

    elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
    return NormalizationResult(
        raw_text=raw_text,
        normalized_text=text,
        corrections=corrections,
        post_process_ms=elapsed_ms,
    )
