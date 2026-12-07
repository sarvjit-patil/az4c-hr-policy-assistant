"""Section-based handbook chunking, table extraction, and text normalization."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Abbreviations defined in Appendix B.1 used to normalize queries and chunks for retrieval.
ABBREVIATIONS: dict[str, str] = {
    "cl": "casual leave",
    "el": "earned leave",
    "sl": "sick leave",
    "lwp": "leave without pay",
    "wfh": "work from home",
    "f&f": "full and final settlement",
    "fnf": "full and final settlement",
    "ctc": "cost to company annual fixed salary",
    "ic": "internal committee",
    "pf": "provident fund",
    "da": "daily allowance",
    "eap": "employee assistance programme counselling",
    "ijp": "internal job moves",
}

STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "get", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "may", "me", "my", "of", "on", "or", "our", "should",
    "so", "tell", "than", "that", "the", "their", "them", "there", "these",
    "they", "this", "to", "up", "us", "was", "we", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your",
})

# Lightweight morphological suffix stripping so inflected words match cleanly.
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "s")


@dataclass(frozen=True)
class ParsedTable:
    """A Markdown table extracted from a handbook section."""

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def format_row(self, row: tuple[str, ...]) -> str:
        """Render one table row as 'Header: Value' pairs."""
        pairs = [f"{h}: {val}" for h, val in zip(self.headers, row)]
        return "; ".join(pairs)


@dataclass
class SectionChunk:
    """One numbered handbook section preserved with its heading, tables, and metadata."""

    section_id: str
    title: str
    chapter_num: str
    chapter_title: str
    chapter_intro: str
    body: str
    tables: list[ParsedTable] = field(default_factory=list)
    is_superseded: bool = False
    superseded_by: str | None = None
    tokens: list[str] = field(default_factory=list)
    title_tokens: list[str] = field(default_factory=list)
    normalized_text: str = ""

    @property
    def full_section_name(self) -> str:
        """Canonical section label matching the handbook (e.g. '4.2 Earned leave')."""
        return f"{self.section_id} {self.title}".strip()


def normalize_for_search(text: str) -> str:
    """Normalize currency, commas in numbers, punctuation, and abbreviations without altering source text."""
    lowered = text.lower()
    # Convert Indian/standard comma-grouped numbers like ₹1,50,000 or 4,500 -> 150000 / 4500.
    lowered = re.sub(r"₹\s*", " inr ", lowered)
    lowered = re.sub(r"(?<=\d),(?=\d)", "", lowered)
    lowered = lowered.replace("f&f", " fnf ")
    return lowered


def _stem_token(tok: str) -> str:
    """Apply conservative suffix stripping for lexical matching."""
    if len(tok) <= 4 or tok.isdigit():
        return tok
    for suffix in _SUFFIXES:
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return tok[:-3] + "y"
            stem = tok[: -len(suffix)]
            return stem[:-1] if len(stem) >= 6 and stem.endswith("e") else stem
    if len(tok) >= 6 and tok.endswith("e"):
        return tok[:-1]
    return tok


def tokenize(text: str, expand_abbreviations: bool = True, remove_stopwords: bool = True) -> list[str]:
    """Tokenize normalized text into search terms with optional abbreviation expansion."""
    norm = normalize_for_search(text)
    # Expand grade ranges like 'g1 to g3' so 'g2' matches 'G1 to G3'.
    norm = re.sub(r"\bg1\s+to\s+g3\b", "g1 g2 g3", norm)
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", norm)
    tokens: list[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
        stemmed = _stem_token(tok)
        if stemmed != tok:
            tokens.append(stemmed)
        if expand_abbreviations and tok in ABBREVIATIONS:
            for exp in ABBREVIATIONS[tok].split():
                if not (remove_stopwords and exp in STOPWORDS):
                    tokens.append(exp)
                    exp_stem = _stem_token(exp)
                    if exp_stem != exp:
                        tokens.append(exp_stem)
    return tokens


def extract_tables(body: str) -> list[ParsedTable]:
    """Extract all Markdown tables from a section body."""
    tables: list[ParsedTable] = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and line.endswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if re.match(r"^\|(?:\s*:?-+:?\s*\|)+\s*$", sep):
                headers = tuple(cell.strip() for cell in line.strip("|").split("|"))
                rows: list[tuple[str, ...]] = []
                j = i + 2
                while j < len(lines):
                    row_line = lines[j].strip()
                    if not (row_line.startswith("|") and row_line.endswith("|")):
                        break
                    cells = tuple(cell.strip() for cell in row_line.strip("|").split("|"))
                    if len(cells) == len(headers):
                        rows.append(cells)
                    j += 1
                tables.append(ParsedTable(headers=headers, rows=rows))
                i = j
                continue
        i += 1
    return tables


def parse_handbook(markdown_text: str) -> list[SectionChunk]:
    """Split the handbook Markdown into section chunks while preserving tables and metadata."""
    chapter_re = re.compile(r"^##\s+(?:(\d+)\.\s+)?(.+?)\s*$")
    section_re = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
    superseded_re = re.compile(r"\(superseded by\s+(\d+\.\d+)\)", re.IGNORECASE)

    chunks: list[SectionChunk] = []
    current_chapter_num = ""
    current_chapter_title = ""
    current_chapter_intro_lines: list[str] = []

    current_sec_id: str | None = None
    current_sec_title = ""
    current_sec_lines: list[str] = []
    in_chapter_intro = False

    def flush_section() -> None:
        if current_sec_id is None:
            return
        body = "\n".join(current_sec_lines).strip()
        intro = "\n".join(current_chapter_intro_lines).strip()
        tables = extract_tables(body)
        is_sup = current_sec_id.startswith("A.") or "appendix a" in current_chapter_title.lower()
        sup_match = superseded_re.search(current_sec_title)
        sup_by = sup_match.group(1) if sup_match else None

        combined_for_search = (
            f"{current_sec_id} {current_sec_title}\n"
            f"{current_chapter_title}\n"
            f"{body}"
        )
        chunks.append(
            SectionChunk(
                section_id=current_sec_id,
                title=current_sec_title,
                chapter_num=current_chapter_num,
                chapter_title=current_chapter_title,
                chapter_intro=intro,
                body=body,
                tables=tables,
                is_superseded=is_sup,
                superseded_by=sup_by,
                tokens=tokenize(combined_for_search),
                title_tokens=tokenize(f"{current_sec_id} {current_sec_title} {current_chapter_title}"),
                normalized_text=normalize_for_search(combined_for_search),
            )
        )

    for raw_line in markdown_text.splitlines():
        chap_match = chapter_re.match(raw_line)
        if chap_match:
            flush_section()
            current_sec_id = None
            current_sec_lines = []
            chap_num = chap_match.group(1) or ""
            chap_title = chap_match.group(2).strip()
            if chap_title.lower() == "contents":
                in_chapter_intro = False
                current_chapter_num = ""
                current_chapter_title = ""
                current_chapter_intro_lines = []
                continue
            current_chapter_num = chap_num
            current_chapter_title = chap_title
            current_chapter_intro_lines = []
            in_chapter_intro = True
            continue

        sec_match = section_re.match(raw_line)
        if sec_match:
            flush_section()
            in_chapter_intro = False
            current_sec_id = sec_match.group(1).strip()
            current_sec_title = sec_match.group(2).strip()
            current_sec_lines = []
            continue

        if current_sec_id is not None:
            current_sec_lines.append(raw_line)
        elif in_chapter_intro:
            current_chapter_intro_lines.append(raw_line)

    flush_section()
    return chunks
