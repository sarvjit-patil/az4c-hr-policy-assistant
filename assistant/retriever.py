"""Hybrid BM25 + TF-IDF retrieval, synonym expansion, and confidence scoring."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import SectionChunk, normalize_for_search, parse_handbook, tokenize

# Generic words that do not anchor a specific policy topic on their own.
GENERIC_TERMS: frozenset[str] = frozenset({
    "allow", "allowed", "allowance", "amount", "annual", "apply", "ask",
    "avail", "available", "benefit", "benefits", "can", "company", "compare",
    "compared", "cover", "covered", "current", "day", "days", "detail",
    "details", "do", "does", "eligible", "employee", "employees", "explain",
    "far", "fee", "fees", "few", "get", "give", "given", "got", "handbook",
    "happen", "happens", "help", "hour", "hours", "hr", "include", "included",
    "info", "information", "instead", "kind", "know", "limit", "limits",
    "long", "many", "maximum", "minimum", "month", "months", "much",
    "multiple", "need", "new", "number", "numbers", "offer", "offers",
    "office", "often", "old", "paid", "past", "pay", "paying", "pays",
    "people", "per", "period", "person", "plan", "please", "policy",
    "policies", "possible", "previous", "provide", "provides", "provided",
    "rate", "receive", "reimburse", "reimbursed", "reimbursement", "related",
    "require", "required", "requires", "rule", "rules", "say", "says",
    "section", "several", "show", "staff", "superseded", "tarangini", "tell",
    "time", "times", "use", "used", "using", "versus", "vs", "want", "week",
    "weeks", "work", "working", "year", "yearly", "years",
    "2020", "2021", "2022", "2023",
})

# Domain synonyms / phrasing variants -> canonical handbook vocabulary.
SYNONYM_GROUPS: list[tuple[tuple[str, ...], str]] = [
    (("wfh", "remote", "remotely", "work from home", "telecommute", "hybrid", "anchor"),
     "work from home hybrid anchor day"),
    (("salary", "ctc", "pay", "payroll", "payslip", "compensation", "wage", "earnings"),
     "salary pay ctc payroll payslip"),
    (("ram", "memory", "spec", "specs", "hardware", "configuration"),
     "memory gb laptop"),
    (("resign", "resignation", "quit", "quitting", "exit", "leaving", "terminate", "termination"),
     "resign resignation notice period leaving"),
    (("fnf", "f&f", "settlement", "relieving", "experience letter", "final pay"),
     "full final settlement relieving experience"),
    (("carry forward", "carryover", "carry over", "encash", "encashment", "unused leave", "accumulate"),
     "carry forward encash unused earned leave"),
    (("hotel", "lodging", "accommodation", "stay", "per diem", "daily allowance", "boarding"),
     "hotel limit daily allowance"),
    (("car", "bike", "two wheeler", "two-wheeler", "scooter", "motorcycle", "auto", "rickshaw", "taxi", "cab", "mileage", "petrol", "fuel", "commute"),
     "vehicle km car two-wheeler taxi auto-rickshaw"),
    (("flight", "air", "plane", "airplane", "train", "rail", "travel class", "business class", "economy class"),
     "class travel train flight economy business"),
    (("parents", "parent", "mother", "father", "mom", "dad", "in-laws", "inlaws"),
     "parents parents-in-law cover"),
    (("spouse", "wife", "husband", "kids", "children", "child", "family"),
     "spouse children family"),
    (("pregnant", "pregnancy", "maternity", "delivery", "expecting", "adopt", "adoption"),
     "maternity adoption child"),
    (("paternity", "fatherhood", "newborn"),
     "paternity birth adoption"),
    (("wedding", "marriage", "marry", "married"),
     "marriage wedding"),
    (("death", "died", "dies", "pass away", "passed away", "bereavement", "funeral", "grandparent", "grandmother", "grandfather"),
     "bereavement family dies grandparent"),
    (("doctor", "medical", "certificate", "sick", "ill", "illness", "unwell", "injury", "hospital"),
     "sick leave medical certificate hospital"),
    (("grace", "late", "tardy", "delay", "delayed"),
     "late arrival grace period"),
    (("weekend", "saturday", "sunday", "comp off", "comp-off", "compensatory"),
     "weekend compensatory off"),
    (("appraisal", "review", "rating", "performance", "increment", "evaluation"),
     "performance review rating"),
    (("referral", "refer", "referred"),
     "referral"),
    (("probation", "probationary", "confirm", "confirmation"),
     "probation confirmed"),
    (("training", "course", "courses", "certification", "certifications", "exam", "upskilling", "learning"),
     "learning certification courses hours"),
    (("gift", "gifts", "bribe", "voucher", "vouchers", "gift card", "hospitality"),
     "gift gifts hospitality vouchers"),
    (("harassment", "posh", "sexual", "internal committee", "misconduct"),
     "harassment internal committee"),
    (("grievance", "complaint", "dispute", "escalate"),
     "grievance ticket"),
    (("password", "passwords"),
     "password passwords"),
    (("stolen laptop", "lost laptop", "damaged laptop", "laptop repair"),
     "laptop lost stolen damaged repair"),
    (("buyback", "buy old laptop"),
     "buy laptop replacement"),
    (("id card", "access card", "badge", "identity card"),
     "id access card"),
    (("checkup", "check-up", "health check", "counselling", "counseling", "therapy", "mental health", "eap"),
     "health check-up counselling eap"),
    (("tax", "income tax", "tds", "form 16", "investment", "pf", "provident", "gratuity"),
     "tax investment form 16 provident fund gratuity"),
    (("holiday", "holidays", "floating", "diwali", "holi", "christmas", "dussehra", "eid", "pongal", "ganesh", "republic", "independence", "gandhi"),
     "holiday public floating 2026"),
    (("visa", "abroad", "international", "overseas", "foreign", "usd", "dollars"),
     "international travel visa"),
    (("client site", "deputation", "on-site", "onsite"),
     "client site deputation"),
    (("chair", "desk", "ergonomic", "furniture"),
     "chair desk equipment home"),
    (("broadband", "home internet", "wifi bill"),
     "home internet allowance"),
    (("combine", "combining", "club", "clubbing"),
     "combining different kinds leave"),
    (("meal", "meals", "dinner", "lunch", "entertainment", "alcohol", "drinks", "client meal", "client meals"),
     "client meals entertainment alcohol"),
    (("intern", "interns", "internship", "consultant", "consultants", "contractor", "contract staff"),
     "interns fixed-term consultants contract staff"),
    (("dress", "dress code", "attire", "clothes", "clothing", "jeans", "t-shirt", "casual dress"),
     "dress code business casual fridays"),
    (("fire", "drill", "drills", "first aid", "visitor", "visitors"),
     "fire drills first aid visitors"),
    (("vacation", "vacations", "pto", "time off"),
     "leave earned casual"),
    (("joining bonus", "sign-on", "signing bonus"),
     "joining bonus"),
    (("night shift", "night rota", "cab", "after 20:00"),
     "night shift rota allowance cab"),
    (("exception", "exceptions", "waiver", "special approval"),
     "exceptions head hr writing"),
    (("letter", "letters", "address proof", "employment letter", "salary certificate"),
     "letters employment address proof salary certificate"),
    (("pantry", "tea", "coffee", "fridge", "water"),
     "pantry tea coffee drinking water"),
    (("environment", "print", "printing", "paper", "shredding", "e-waste", "recycle", "carpool", "cycle"),
     "printing paper carpool cycle e-waste"),
]

# Explicit grade aliases so "grade 2" or "G2" matches reliably.
_GRADE_RE = re.compile(r"\bgrade\s*([1-4])\b", re.IGNORECASE)


@dataclass
class RetrievalResult:
    """Scored section match returned by HandbookIndex."""

    chunk: SectionChunk
    score: float
    bm25_score: float
    cosine_score: float
    anchor_coverage: float
    matched_anchors: list[str]
    unmatched_anchors: list[str]


def expand_query(query: str) -> str:
    """Expand a user query with canonical HR terms while keeping original words."""
    norm = normalize_for_search(query)
    norm = _GRADE_RE.sub(r"grade g\1", norm)
    additions: list[str] = []
    for triggers, expansion in SYNONYM_GROUPS:
        for trig in triggers:
            if re.search(rf"\b{re.escape(trig)}\b", norm):
                additions.append(expansion)
                break
    return f"{norm} {' '.join(additions)}".strip()


def extract_anchor_terms(query: str) -> list[str]:
    """Extract distinctive content tokens from the original query (without synonym inflation)."""
    norm = normalize_for_search(query)
    norm = _GRADE_RE.sub(r"g\1", norm)
    raw = re.findall(r"[a-z0-9]+", norm)
    anchors: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if tok in GENERIC_TERMS or tok in {"a", "an", "the", "is", "are", "was", "were", "am", "be",
                                           "in", "on", "at", "to", "for", "of", "by", "from", "with",
                                           "as", "or", "and", "not", "no", "if", "it", "its", "my",
                                           "me", "i", "we", "our", "you", "your", "they", "their",
                                           "what", "when", "where", "which", "who", "how", "why",
                                           "does", "do", "did", "can", "could", "will", "would",
                                           "should", "may", "might", "have", "has", "had", "get",
                                           "about", "between", "during", "after", "before", "into",
                                           "than", "that", "this", "these", "those", "any", "some",
                                           "all", "both", "each", "more", "most", "other", "such",
                                           "only", "also", "still", "even", "just", "there"}:
            continue
        if tok not in seen:
            seen.add(tok)
            anchors.append(tok)
    return anchors


def _anchor_matches_chunk(anchor: str, chunk_token_set: set[str], chunk_norm: str) -> bool:
    """Check if an anchor term or its direct synonym group matches the chunk."""
    if anchor in chunk_token_set or re.search(rf"\b{re.escape(anchor)}\b", chunk_norm):
        return True
    # Check tokenized stem
    for t in tokenize(anchor, expand_abbreviations=True, remove_stopwords=False):
        if t in chunk_token_set:
            return True
    # Check if anchor belongs to a synonym group whose canonical terms appear in the chunk
    for triggers, expansion in SYNONYM_GROUPS:
        if anchor in triggers or any(anchor in trig.split() for trig in triggers if " " not in trig):
            exp_tokens = set(tokenize(expansion, expand_abbreviations=False, remove_stopwords=True))
            if exp_tokens & chunk_token_set:
                return True
    return False


class HandbookIndex:
    """Hybrid BM25 + TF-IDF cosine retriever over current (non-superseded) handbook sections."""

    def __init__(self, markdown_text: str, k1: float = 1.5, b: float = 0.65) -> None:
        all_chunks = parse_handbook(markdown_text)
        self.all_chunks = all_chunks
        # Exclude Appendix A (superseded policies) from retrieval; keep Appendix B separate.
        self.chunks: list[SectionChunk] = [
            c for c in all_chunks if not c.is_superseded and not c.section_id.startswith("B.")
        ]
        self.abbreviation_chunk: SectionChunk | None = next(
            (c for c in all_chunks if c.section_id == "B.1"), None
        )
        self.k1 = k1
        self.b = b

        self._n_docs = len(self.chunks)
        self._doc_tf: list[Counter[str]] = []
        self._title_tf: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._token_sets: list[set[str]] = []
        self._tfidf_norms: list[float] = []

        for chunk in self.chunks:
            tf = Counter(chunk.tokens)
            ttf = Counter(chunk.title_tokens)
            self._doc_tf.append(tf)
            self._title_tf.append(ttf)
            self._doc_lens.append(len(chunk.tokens))
            self._token_sets.append(set(chunk.tokens))
            for term in tf:
                self._df[term] += 1

        self._avgdl = sum(self._doc_lens) / max(self._n_docs, 1)
        self._idf: dict[str, float] = {
            term: math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._df.items()
        }

        # Precompute L2 norms for TF-IDF cosine similarity.
        for tf in self._doc_tf:
            sq_sum = 0.0
            for term, count in tf.items():
                w = (1.0 + math.log(count)) * self._idf.get(term, 0.0)
                sq_sum += w * w
            self._tfidf_norms.append(math.sqrt(sq_sum) or 1.0)

    def _bm25_score(self, q_tokens: list[str], doc_idx: int) -> float:
        tf = self._doc_tf[doc_idx]
        ttf = self._title_tf[doc_idx]
        dl = self._doc_lens[doc_idx]
        score = 0.0
        for term in q_tokens:
            if term not in tf and term not in ttf:
                continue
            idf = self._idf.get(term, 0.5)
            freq = tf.get(term, 0)
            if freq > 0:
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1.0))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            # Title boost rewards direct section heading alignment.
            if term in ttf:
                score += 2.2 * idf
        return score

    def _cosine_score(self, q_tf: Counter[str], doc_idx: int) -> float:
        doc_tf = self._doc_tf[doc_idx]
        dot = 0.0
        q_sq = 0.0
        for term, q_count in q_tf.items():
            idf = self._idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            qw = (1.0 + math.log(q_count)) * idf
            q_sq += qw * qw
            d_count = doc_tf.get(term, 0)
            if d_count > 0:
                dw = (1.0 + math.log(d_count)) * idf
                dot += qw * dw
        if q_sq <= 0.0:
            return 0.0
        return dot / (math.sqrt(q_sq) * self._tfidf_norms[doc_idx])

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """Rank current handbook sections using hybrid BM25 + TF-IDF + anchor coverage."""
        expanded = expand_query(query)
        q_tokens = tokenize(expanded, expand_abbreviations=True, remove_stopwords=True)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        anchors = extract_anchor_terms(query)

        # Also detect explicit section reference like "4.2" or "section 8.1" in query.
        explicit_sec_match = re.search(r"\b(\d+\.\d+)\b", query)
        explicit_sec = explicit_sec_match.group(1) if explicit_sec_match else None

        raw_bm25 = [self._bm25_score(q_tokens, idx) for idx in range(self._n_docs)]
        max_bm25 = max(raw_bm25) if raw_bm25 else 0.0

        results: list[RetrievalResult] = []
        for idx, chunk in enumerate(self.chunks):
            bm25 = raw_bm25[idx]
            cos = self._cosine_score(q_tf, idx)
            norm_bm25 = (bm25 / max_bm25) if max_bm25 > 0 else 0.0

            matched_anchors: list[str] = []
            unmatched_anchors: list[str] = []
            for anc in anchors:
                if _anchor_matches_chunk(anc, self._token_sets[idx], chunk.normalized_text):
                    matched_anchors.append(anc)
                else:
                    unmatched_anchors.append(anc)

            anchor_cov = (len(matched_anchors) / len(anchors)) if anchors else 0.0
            title_token_set = set(chunk.title_tokens)
            title_matches = sum(
                1 for anc in anchors
                if _anchor_matches_chunk(anc, title_token_set, chunk.title.lower())
            )
            title_cov = (title_matches / len(anchors)) if anchors else 0.0

            # Bigram phrase bonus when adjacent distinctive query words appear together in title/body.
            phrase_bonus = 0.0
            if len(anchors) >= 2:
                title_lower = chunk.title.lower()
                for a1, a2 in zip(anchors, anchors[1:]):
                    bigram = f"{a1} {a2}"
                    if bigram in title_lower:
                        phrase_bonus += 0.25
                    elif bigram in chunk.normalized_text:
                        phrase_bonus += 0.10

            # Hybrid fusion: normalized BM25 + TF-IDF cosine + anchor & title coverage + phrase bonus.
            hybrid = 0.45 * norm_bm25 + 0.25 * cos + 0.35 * anchor_cov + 0.30 * title_cov + phrase_bonus
            if explicit_sec and chunk.section_id == explicit_sec:
                hybrid += 0.8

            # Small tie-breaker bonus when absolute BM25 is meaningful.
            if bm25 < 1.0 and cos < 0.08:
                hybrid *= 0.4

            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=hybrid,
                    bm25_score=bm25,
                    cosine_score=cos,
                    anchor_coverage=anchor_cov,
                    matched_anchors=matched_anchors,
                    unmatched_anchors=unmatched_anchors,
                )
            )

        results.sort(key=lambda r: (r.score, r.bm25_score), reverse=True)
        return results[:top_k]
