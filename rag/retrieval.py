"""Hybrid retrieval and the formatting of what was found."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import quote

from .config import Settings
from .db import Database
from .llm import LLM, vector_literal

_SOURCE_LABELS = {"paperless": "Paperless-ngx", "nextcloud": "Nextcloud"}


@dataclass
class Place:
    """One place a document lives: a Paperless-ngx document or a Nextcloud file."""

    source: str
    label: str
    url: str
    title: str
    path: str | None
    metadata: dict


@dataclass
class Source:
    """A retrieved document with the excerpts that matched."""

    number: int
    document_id: int
    title: str
    places: list[Place]
    excerpts: list[tuple[int, str]] = field(default_factory=list)  # (chunk index, text)
    score: float = 0.0
    similarity: float = 0.0

    @property
    def url(self) -> str:
        return self.places[0].url if self.places else ""


def build_tsquery(query: str) -> str | None:
    """OR together the query's words for the keyword leg (safe input for to_tsquery)."""
    words: list[str] = []
    for word in re.findall(r"[^\W_]+", query.lower()):
        if (len(word) >= 3 or any(ch.isdigit() for ch in word)) and word not in words:
            words.append(word)
    return " | ".join(words[:16]) or None


def place_url(settings: Settings, source: str, source_id: str) -> str:
    if source == "paperless":
        return f"{settings.paperless_public_url}/documents/{quote(source_id)}/details"
    if source == "nextcloud" and source_id.isdigit():
        return f"{settings.nextcloud_public_url}/index.php/f/{source_id}"
    return ""


def retrieve(settings: Settings, db: Database, llm: LLM, query: str, top_k: int | None = None) -> list[Source]:
    query = query.strip()
    if not query:
        return []
    vector = vector_literal(llm.embed_query(query))
    hits = db.search(vector, build_tsquery(query), top_k or settings.top_k, settings.candidates, settings.rrf_k)
    if not hits:
        return []

    # Keep the best-ranked excerpts that fit the context budget (always at least one).
    kept, used = [], 0
    for hit in hits:
        if kept and used + len(hit.text) > settings.max_context_chars:
            break
        kept.append(hit)
        used += len(hit.text)

    info = db.documents_with_locations(sorted({h.document_id for h in kept}))
    sources: dict[int, Source] = {}
    for hit in kept:
        source = sources.get(hit.document_id)
        if source is None:
            doc = info.get(hit.document_id, {"title": "Untitled", "locations": []})
            places = [
                Place(
                    source=loc["source"],
                    label=_SOURCE_LABELS.get(loc["source"], loc["source"]),
                    url=place_url(settings, loc["source"], loc["source_id"]),
                    title=loc["title"],
                    path=loc["path"],
                    metadata=loc["metadata"] or {},
                )
                for loc in doc["locations"]
            ]
            source = sources[hit.document_id] = Source(
                number=len(sources) + 1,
                document_id=hit.document_id,
                title=places[0].title if places else doc["title"],
                places=places,
                score=hit.score,
                similarity=hit.similarity,
            )
        source.excerpts.append((hit.idx, hit.text))
    for source in sources.values():
        source.excerpts.sort()
    return list(sources.values())


def _describe(source: Source) -> str:
    """One line of document metadata for the model."""
    parts = []
    for place in source.places:
        parts.append(f"{place.label}: {place.path}" if place.path else place.label)
    meta = source.places[0].metadata if source.places else {}
    for key, label in (("date", "Date"), ("correspondent", "Correspondent"), ("document_type", "Type")):
        if meta.get(key):
            parts.append(f"{label}: {meta[key]}")
    if meta.get("tags"):
        parts.append("Tags: " + ", ".join(meta["tags"]))
    return " | ".join(parts)


def format_context(sources: list[Source]) -> str:
    blocks = []
    for source in sources:
        lines = [f"[{source.number}] {source.title}"]
        described = _describe(source)
        if described:
            lines.append(described)
        for _idx, text in source.excerpts:
            lines.append("Excerpt:\n" + text)
        blocks.append("\n".join(lines))
    return "\n\n-----\n\n".join(blocks)


def cited_numbers(answer: str) -> set[int]:
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    numbers: set[int] = set()
    for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return numbers


def _md(text: str) -> str:
    return re.sub(r"([\[\]\\])", r"\\\1", text)


def format_sources_markdown(sources: list[Source], answer: str = "") -> str:
    """The list appended to an answer: cited documents, or all of them if none was cited."""
    if not sources:
        return ""
    cited = cited_numbers(answer)
    shown = [s for s in sources if s.number in cited] or sources
    lines = ["", "", "---", "**Sources**", ""]
    for source in shown:
        if not source.places:
            lines.append(f"- **[{source.number}]** {_md(source.title)}")
            continue
        first, others = source.places[0], source.places[1:]
        name = f"[{_md(source.title)}]({first.url})" if first.url else _md(source.title)
        line = f"- **[{source.number}]** {name} · {first.label}"
        if first.path:
            line += f" `{first.path}`"
        for other in others:
            where = f"[{other.label}]({other.url})" if other.url else other.label
            line += f" · also in {where}" + (f" `{other.path}`" if other.path else "")
        lines.append(line)
    return "\n".join(lines) + "\n"
