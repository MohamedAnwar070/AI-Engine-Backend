"""Group text blocks into overlapping passages of about 900 characters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, List, Optional

from app.documents.extract import Block
from app.documents.tokenizer import UNSPACED_SCRIPT

CHUNK_CHARS = 900
OVERLAP_CHARS = 150

# From the most natural place to break to the least.
_BREAKS = [
    re.compile(r"\n\n+"),
    re.compile(r"(?<=[.!?\u0964])\s+|(?<=[\u3002\uff01\uff1f])"),
    re.compile(r"\n"),
    re.compile(r"\s+"),
]


@dataclass
class Chunk:
    index: int
    text: str
    page: Optional[int]
    heading: Optional[str]


@dataclass
class _Section:
    page: Optional[int]
    heading: Optional[str]
    blocks: List[Block]


def contextual_text(filename: str, heading: Optional[str], text: str) -> str:
    """What is embedded and keyword-indexed: the passage plus where it is from."""
    source = f"{filename} > {heading}" if heading else filename
    return f"{source}\n{text}"


def chunk_blocks(blocks: List[Block]) -> List[Chunk]:
    chunks: List[Chunk] = []
    for section in _sections(blocks):
        for text in _pack(section.blocks):
            chunks.append(Chunk(len(chunks), text, section.page, section.heading))
    return chunks


def _sections(blocks: List[Block]) -> Iterator[_Section]:
    """Split where the page changes or a new heading starts.

    Headings that directly follow each other stay together, so a title is not
    left alone in a passage of its own.
    """
    current: Optional[_Section] = None
    heading: Optional[str] = None
    for block in blocks:
        if block.is_heading:
            heading = " ".join(block.text.split())[:200]
        starts_new = current is None or block.page != current.page
        if block.is_heading and current is not None:
            starts_new = starts_new or not all(b.is_heading for b in current.blocks)
        if starts_new:
            if current is not None:
                yield current
            current = _Section(block.page, heading, [])
        current.heading = heading
        current.blocks.append(block)
    if current is not None:
        yield current


def _pack(blocks: List[Block]) -> Iterator[str]:
    current = ""
    for block in blocks:
        separator = "\n" if block.is_row or block.is_heading else "\n\n"
        for piece in _split(block.text + separator):
            if current and len((current + piece).rstrip()) > CHUNK_CHARS:
                yield current.strip()
                current = "" if block.is_row else _overlap(current.rstrip())
            current += piece
    if current.strip():
        yield current.strip()


def _split(text: str, level: int = 0) -> Iterator[str]:
    """Pieces no longer than a chunk that join back into exactly the input."""
    if len(text.rstrip()) <= CHUNK_CHARS:
        yield text
        return
    if level == len(_BREAKS):
        # One unbroken run, such as a long URL or encoded data.
        for start in range(0, len(text), CHUNK_CHARS):
            yield text[start : start + CHUNK_CHARS]
        return
    start = 0
    for match in _BREAKS[level].finditer(text):
        if match.end() > start:
            yield from _split(text[start : match.end()], level + 1)
            start = match.end()
    if start < len(text):
        yield from _split(text[start:], level + 1)


def _overlap(text: str) -> str:
    """The last few words of a chunk, starting at the beginning of a word."""
    if len(text) <= OVERLAP_CHARS:
        return ""
    tail = text[-OVERLAP_CHARS:]
    if not text[-OVERLAP_CHARS - 1].isspace():
        space = re.search(r"\s", tail)
        if space:
            tail = tail[space.end() :]
        elif not UNSPACED_SCRIPT.search(tail):
            return ""
    tail = tail.lstrip()
    return tail if not tail or UNSPACED_SCRIPT.match(tail[-1]) else tail + " "
