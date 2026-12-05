"""Indian financial terminology lexicon, sector keyterm profiles, and context gates."""

from __future__ import annotations

from dataclasses import dataclass
from metaphone import doublemetaphone


@dataclass(frozen=True)
class LexiconEntry:
    """Canonical financial term with phonetic index and gating rules."""

    canonical: str
    aliases: tuple[str, ...] = ()
    requires_context: bool = True
    case_sensitive_keep: bool = True


# Sector-scoped keyterms kept comfortably under Deepgram Nova-3's 500-token limit.
# Supports dynamic mid-stream swapping via WebSocket Configure messages.
SECTOR_KEYTERMS: dict[str, list[str]] = {
    "all": [
        # Core Metrics & Acronyms
        "EBITDA", "PAT", "PBT", "NIM", "GNPA", "NNPA", "ROCE", "ROE",
        "CASA", "AUM", "ARPU", "CAPEX", "OPEX", "EPS", "P/E", "EV/EBITDA",
        "CAGR", "YoY", "QoQ", "bps",
        # Currency, Units & Periods
        "crore", "lakh", "FY25", "FY26", "FY27", "Q1", "Q2", "Q3", "Q4",
        "H1", "H2", "9M",
        # Indian Market Entities & Tickers
        "NSE", "BSE", "SEBI", "RBI", "Nifty 50", "Sensex", "FII", "DII",
        "NBFC", "HDFC Bank", "ICICI Bank", "Bajaj Finserv", "TCS",
        "Infosys", "L&T", "M&M", "Trent", "Dixon Tech", "KPIT Technologies",
    ],
    "banking_nbfc": [
        "HDFC Bank", "ICICI Bank", "Bajaj Finserv", "NBFC", "RBI", "SEBI",
        "PAT", "PBT", "NIM", "GNPA", "NNPA", "CASA", "AUM", "ROCE", "ROE",
        "ARPU", "P/E", "bps", "YoY", "QoQ", "crore", "lakh",
        "Q1", "Q2", "Q3", "Q4", "FY25", "FY26", "FY27", "Nifty 50", "Sensex",
        "FII", "DII",
    ],
    "it_tech": [
        "TCS", "Infosys", "KPIT", "KPIT Technologies", "Dixon Tech",
        "EBITDA", "EV/EBITDA", "PAT", "PBT", "ROCE", "ROE", "CAGR",
        "CAPEX", "OPEX", "EPS", "P/E", "bps", "YoY", "QoQ", "crore",
        "Q1", "Q2", "Q3", "Q4", "FY25", "FY26", "FY27", "Nifty 50", "FII", "DII",
    ],
    "consumer_auto": [
        "Trent", "Dixon Tech", "M&M", "L&T", "Bajaj Finserv",
        "EBITDA", "PAT", "ARPU", "AUM", "CAPEX", "OPEX", "CAGR", "ROCE",
        "P/E", "EV/EBITDA", "bps", "YoY", "QoQ", "crore", "lakh",
        "Q1", "Q2", "Q3", "Q4", "FY25", "FY26", "FY27", "Nifty 50", "Sensex",
        "FII", "DII",
    ],
}

SECTOR_LABELS: dict[str, str] = {
    "all": "All Indian Equities",
    "banking_nbfc": "Banking & NBFCs",
    "it_tech": "IT & Tech",
    "consumer_auto": "Consumer, Auto & Infra",
}


def get_keyterms(sector: str = "all", max_tokens: int = 450) -> list[str]:
    """Return keyterms for a sector profile capped safely below Nova-3's 500-token limit."""
    terms = SECTOR_KEYTERMS.get(sector, SECTOR_KEYTERMS["all"])
    selected: list[str] = []
    approx_tokens = 0
    for term in terms:
        # Conservative token estimate: split by whitespace/punctuation + 1 buffer
        est = max(1, len(term.replace("/", " ").replace("&", " ").split()))
        if approx_tokens + est > max_tokens:
            break
        selected.append(term)
        approx_tokens += est
    return selected


# Canonical financial lexicon entries used for context-gated phonetic + fuzzy correction.
LEXICON_ENTRIES: tuple[LexiconEntry, ...] = (
    # Acronyms & Metrics
    LexiconEntry("EBITDA", ("ebitda", "ebita", "ebidta", "abida", "evita", "bipda", "bitda", "ebit da", "e bit da", "a bit of", "bit of", "a bitter", "e beta"), requires_context=True),
    LexiconEntry("PAT", ("pat", "p a t", "p.a.t."), requires_context=True),
    LexiconEntry("PBT", ("pbt", "p b t", "p.b.t."), requires_context=True),
    LexiconEntry("NIM", ("nim", "n i m", "n.i.m.", "neem", "nin"), requires_context=True),
    LexiconEntry("GNPA", ("gnpa", "gmpa", "g n p a", "g.n.p.a.", "genpa", "jennpa", "g n p"), requires_context=True),
    LexiconEntry("NNPA", ("nnpa", "nmpa", "n n p a", "n.n.p.a.", "enpa", "anand pa"), requires_context=True),
    LexiconEntry("ROCE", ("roce", "r o c e", "rosey", "rosie", "rocy", "rocky", "rosi"), requires_context=True),
    LexiconEntry("ROE", ("roe", "r o e"), requires_context=True),
    LexiconEntry("CASA", ("casa", "c a s a", "kasa", "cassa", "gaza"), requires_context=True),
    LexiconEntry("AUM", ("aum", "a u m", "aun", "om"), requires_context=True),
    LexiconEntry("ARPU", ("arpu", "a r p u", "arpoo", "arp you", "rpo"), requires_context=True),
    LexiconEntry("CAPEX", ("capex", "cap ex", "cap-ex", "cap x", "kpx", "k pex", "k-pex", "k-px"), requires_context=True),
    LexiconEntry("OPEX", ("opex", "op ex", "op-ex", "op x", "o p e x"), requires_context=True),
    LexiconEntry("EPS", ("eps", "e p s"), requires_context=True),
    LexiconEntry("CAGR", ("cagr", "c a g r", "kagar", "kagr", "cagger", "cager", "segar", "cagar", "kager"), requires_context=True),
    LexiconEntry("YoY", ("yoy", "y o y", "why oh why", "why or why", "y-o-y"), requires_context=False),
    LexiconEntry("QoQ", ("qoq", "q o q", "queue oh queue", "queue or queue", "cue oh cue", "cue or cue", "q-o-q", "q on q", "q or q"), requires_context=False),
    LexiconEntry("bps", ("bps", "bips", "b p s", "b.p.s.", "beeps"), requires_context=True),
    # Market Entities & Regulators
    LexiconEntry("NSE", ("nse", "n s e"), requires_context=True),
    LexiconEntry("BSE", ("bse", "b s e"), requires_context=True),
    LexiconEntry("SEBI", ("sebi", "s e b i", "seby", "scbi", "saybi", "say be"), requires_context=True),
    LexiconEntry("RBI", ("rbi", "r b i"), requires_context=False),
    LexiconEntry("FII", ("fii", "f i i", "f i eyes"), requires_context=True),
    LexiconEntry("DII", ("dii", "d i i"), requires_context=True),
    LexiconEntry("NBFC", ("nbfc", "n b f c", "and bfc", "nbfc's"), requires_context=False),
    LexiconEntry("Sensex", ("sensex", "sen sex", "cen sex"), requires_context=False),
    LexiconEntry("HDFC Bank", ("hdfc bank", "h d f c bank"), requires_context=False),
    LexiconEntry("ICICI Bank", ("icici bank", "i c i c i bank"), requires_context=False),
    LexiconEntry("Bajaj Finserv", ("bajaj finserv", "bajaj fin serve", "bajaj fin surf", "bajaj finser", "bajat finserve"), requires_context=False),
    LexiconEntry("TCS", ("tcs", "t c s"), requires_context=True),
    LexiconEntry("Infosys", ("infosys", "info sys", "in forces"), requires_context=True),
    LexiconEntry("M&M", ("m and m",), requires_context=True),
    LexiconEntry("Trent", ("trent", "drent"), requires_context=True),
    LexiconEntry("Dixon Tech", ("dixon tech", "dickson tech"), requires_context=False),
    LexiconEntry("KPIT", ("kpit", "k p i t", "kp it", "ktit"), requires_context=True),
)


# Strong financial anchors for context-gated matching within a +/-6 token window
# (generic English verbs/adjectives are excluded to avoid over-correction in normal prose).
STRONG_FINANCIAL_ANCHORS: frozenset[str] = frozenset({
    "ebitda", "pat", "pbt", "nim", "gnpa", "nnpa", "roce", "roe", "casa", "aum",
    "arpu", "capex", "opex", "eps", "cagr", "yoy", "qoq", "bps", "bips",
    "crore", "crores", "crow", "lakh", "lakhs", "rupee", "rupees", "rs", "inr",
    "margin", "margins", "ratio", "ratios", "multiple", "multiples", "valuation",
    "valuations", "revenue", "profit", "profits", "earnings", "concall", "guidance",
    "accruals", "debt", "leverage", "outflows", "inflows", "lenders", "mid-cap",
    "midcap", "nbfc", "sebi", "rbi", "nse", "bse", "nifty",
    "sensex", "fii", "dii", "hdfc", "icici", "bajaj", "finserv", "tcs", "infosys",
    "kpit", "dixon", "trent", "fy24", "fy25", "fy26", "fy27", "fy28",
    "q1", "q2", "q3", "q4", "h1", "h2", "9m", "ev", "p/e", "pe",
})


# High-risk English homophones that must ONLY convert with strong financial corroboration.
STRICT_CONTEXT_TERMS: frozenset[str] = frozenset({
    "a bit of", "bit of", "a bitter", "neem", "nin", "pat", "om",
    "pe", "beeps", "crow", "crows", "lack", "lacks", "trent",
    "rocky", "rosey", "rosie", "casa", "kasa", "gaza", "m and m",
})


def build_phonetic_index() -> dict[str, list[tuple[str, str]]]:
    """Precompute Double Metaphone keys -> list of (candidate_phrase, canonical_term)."""
    index: dict[str, list[tuple[str, str]]] = {}
    for entry in LEXICON_ENTRIES:
        candidates = {entry.canonical.lower(), *(a.lower() for a in entry.aliases)}
        for cand in candidates:
            # Index unigram phonetic codes; multi-word candidates use exact/fuzzy phrase lookup
            if " " not in cand and "/" not in cand and "." not in cand:
                p1, p2 = doublemetaphone(cand)
                for code in (p1, p2):
                    if code:
                        index.setdefault(code, []).append((cand, entry.canonical))
    return index


PHONETIC_INDEX = build_phonetic_index()

# Exact alias -> canonical lookup (lowercase)
ALIAS_TO_CANONICAL: dict[str, tuple[str, bool]] = {}
for _entry in LEXICON_ENTRIES:
    for _alias in (_entry.canonical.lower(), *(_a.lower() for _a in _entry.aliases)):
        ALIAS_TO_CANONICAL[_alias] = (_entry.canonical, _entry.requires_context)
