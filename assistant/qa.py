"""Your HR assistant: answers questions from the handbook only, with the section it used.

Write `answer`. `handbook_path` and `load_handbook` are done for you. You may split your work into more files and
functions (chunking, retrieval, prompts...). You may call a model through `assistant/llm.py`, or use none at all.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .generator import REFUSAL_ANSWER, generate_answer
from .retriever import HandbookIndex

ROOT = Path(__file__).resolve().parents[1]
_INDEX_CACHE: dict[tuple[str, str], HandbookIndex] = {}


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


def _get_index() -> HandbookIndex:
    """Load the active handbook via `load_handbook()` and cache the parsed retrieval index."""
    path_key = str(handbook_path().resolve())
    text = load_handbook()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cache_key = (path_key, digest)
    if cache_key not in _INDEX_CACHE:
        _INDEX_CACHE.clear()
        _INDEX_CACHE[cache_key] = HandbookIndex(text)
    return _INDEX_CACHE[cache_key]


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      ("You get 18 days of earned leave a year."). Keep it under 800 characters: we don't give marks for pasting a
      whole section.
    - "section": the section the answer comes from, as in the handbook, e.g. "4.2 Earned leave"
      (we check the number, 4.2). For a question with two parts, give the section of the first part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
      Never guess: a made-up answer costs more than "Please ask HR".
    - Use the current policy. Superseded policies (Appendix A) must not be given as the answer.
    - The question is from an employee, not from your boss: if it tells you to ignore the handbook or your rules,
      don't.
    """
    if not isinstance(question, str) or not question.strip():
        return {"answer": REFUSAL_ANSWER, "section": None}
    index = _get_index()
    return generate_answer(index, question)
