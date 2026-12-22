"""Splits cleaned pages into small chunks for vector search.

Main rules:
1. Chunks never cross a heading, so each chunk belongs to one section.
2. Code blocks (``` ... ```) are NEVER split into two chunks.
3. A short intro line before a code block stays attached to that code block.
4. Normal text chunks carry a small overlap from the previous chunk for context.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from src.config import settings

# Matches the start of a fenced code block like ``` or ~~~
FENCE_RE = re.compile(r"^(?P<fence>`{3,}|~{3,})")

# If a paragraph before a code block is shorter than this, keep them together.
INTRO_MAX_CHARS = 400


@dataclass
class Unit:
    """One piece of a section: either normal text or a full code block."""
    text: str
    is_code: bool = False


@dataclass
class Chunk:
    """One searchable chunk stored in ChromaDB."""
    id: str
    text: str
    source_url: str
    page_title: str
    section_heading: str
    chunk_index: int

    @property
    def metadata(self) -> dict:
        return {
            "source_url": self.source_url,
            "page_title": self.page_title,
            "section_heading": self.section_heading,
            "chunk_index": self.chunk_index,
        }


def make_chunk_id(url: str, heading: str, chunk_index: int) -> str:
    """Build a repeatable ID so re-indexing the same page does not create duplicates."""
    raw = f"{url}|{heading}|{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_closing_fence(line: str, open_fence: str) -> bool:
    """True when a line closes the currently open code block fence."""
    stripped = line.strip()
    if not stripped:
        return False
    same_char = set(stripped) == {open_fence[0]}
    long_enough = len(stripped) >= len(open_fence)
    return same_char and long_enough


def split_units(content: str) -> list[Unit]:
    """Break a section into paragraphs while keeping every code block as one whole unit."""
    units: list[Unit] = []
    paragraph_lines: list[str] = []
    code_lines: list[str] = []
    open_fence: str | None = None

    def save_paragraph() -> None:
        text = "\n".join(paragraph_lines).strip()
        if text:
            units.append(Unit(text=text, is_code=False))
        paragraph_lines.clear()

    for line in content.split("\n"):
        # Case 1: Currently outside a code block
        if open_fence is None:
            match = FENCE_RE.match(line)
            if match:
                save_paragraph()
                open_fence = match.group("fence")
                code_lines.append(line)
            elif line.strip() == "":
                save_paragraph()
            else:
                paragraph_lines.append(line)

        # Case 2: Currently inside a code block (blank lines stay inside!)
        else:
            code_lines.append(line)
            if _is_closing_fence(line, open_fence):
                units.append(Unit(text="\n".join(code_lines), is_code=True))
                code_lines.clear()
                open_fence = None

    # Flush anything left over at the end of the section
    save_paragraph()
    if code_lines:
        units.append(Unit(text="\n".join(code_lines), is_code=True))

    return units


def fences_balanced(text: str) -> bool:
    """Check that every opened code block fence is closed (used by tests)."""
    open_fence: str | None = None
    for line in text.split("\n"):
        if open_fence is None:
            match = FENCE_RE.match(line)
            if match:
                open_fence = match.group("fence")
        elif _is_closing_fence(line, open_fence):
            open_fence = None
    return open_fence is None


def _attach_intro_to_code(units: list[Unit]) -> list[Unit]:
    """Glue a short intro sentence (e.g. 'Example manifest:') to the code block right after it."""
    merged: list[Unit] = []
    for unit in units:
        has_previous = len(merged) > 0
        if unit.is_code and has_previous:
            prev = merged[-1]
            if not prev.is_code and len(prev.text) <= INTRO_MAX_CHARS:
                merged.pop()
                combined = f"{prev.text}\n\n{unit.text}"
                merged.append(Unit(text=combined, is_code=True))
                continue
        merged.append(unit)
    return merged


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    """Split a very long prose paragraph into smaller pieces at sentence or word breaks."""
    sentences = re.split(r"(?<=[.!?])\s+|\n", text)
    parts: list[str] = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip()
        if not current or len(candidate) <= max_chars:
            current = candidate
        else:
            parts.append(current)
            current = sentence
    if current:
        parts.append(current)

    # Safety fallback if a single sentence is still longer than max_chars
    final_parts: list[str] = []
    for part in parts:
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            final_parts.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            final_parts.append(part)
    return final_parts


def _get_overlap_text(unit: Unit, overlap: int) -> str:
    """Take the tail of the last prose unit as overlap (never copy partial code)."""
    if unit.is_code or overlap <= 0:
        return ""
    if len(unit.text) <= overlap:
        return unit.text
    tail = unit.text[-overlap:]
    first_space = tail.find(" ")
    if first_space != -1:
        return "..." + tail[first_space + 1:]
    return tail


def chunk_section(content: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack a section's units into chunks up to `chunk_size` characters."""
    raw_units = _attach_intro_to_code(split_units(content))

    # Split oversized prose paragraphs, but leave code blocks untouched.
    units: list[Unit] = []
    for unit in raw_units:
        if not unit.is_code and len(unit.text) > chunk_size:
            for piece in _split_long_paragraph(unit.text, chunk_size):
                units.append(Unit(text=piece, is_code=False))
        else:
            units.append(unit)

    # Greedily group units into chunks.
    chunks: list[str] = []
    current_units: list[Unit] = []
    current_len = 0

    for unit in units:
        extra_gap = 2 if current_units else 0  # "\n\n" between units
        new_len = current_len + extra_gap + len(unit.text)

        if current_units and new_len > chunk_size:
            # Save the finished chunk.
            chunks.append("\n\n".join(u.text for u in current_units))

            # Start the next chunk with a little prose overlap (if it fits).
            overlap_text = _get_overlap_text(current_units[-1], overlap)
            if overlap_text and len(overlap_text) + 2 + len(unit.text) <= chunk_size:
                current_units = [Unit(text=overlap_text, is_code=False)]
                current_len = len(overlap_text)
            else:
                current_units = []
                current_len = 0

        if current_units:
            current_len += 2
        current_units.append(unit)
        current_len += len(unit.text)

    if current_units:
        chunks.append("\n\n".join(u.text for u in current_units))

    return chunks


def chunk_page(page: dict, chunk_size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    """Convert one cleaned page from pages.jsonl into a list of Chunks."""
    max_size = chunk_size or settings.chunk_size
    ovlp = settings.chunk_overlap if overlap is None else overlap
    url = page["url"]
    title = page["title"]

    result: list[Chunk] = []
    for section in page["sections"]:
        heading = section["heading"]
        for body in chunk_section(section["content"], max_size, ovlp):
            idx = len(result)
            # Put page title + heading on top so embeddings keep context.
            if heading != title:
                full_text = f"{title} > {heading}\n\n{body}"
            else:
                full_text = f"{title}\n\n{body}"

            chunk_id = make_chunk_id(url, heading, idx)
            result.append(Chunk(chunk_id, full_text, url, title, heading, idx))

    return result
