"""Turn an uploaded file into text blocks that remember their page and heading."""

from __future__ import annotations

import asyncio
import csv
import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterator, List, Optional

from app.core.errors import BadRequestError

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PAGES = 300
MAX_CHUNKS = 1500
# More text than this cannot fit in MAX_CHUNKS, so extraction stops early.
MAX_TEXT_CHARS = 2_000_000
MAX_DOCX_XML_BYTES = 30 * 1024 * 1024
MAX_DOCX_TOTAL_BYTES = 100 * 1024 * 1024
MAX_DOCX_ENTRIES = 5000
PARSE_SECONDS = 45
# Also covers the wait for a free worker, so it is longer than PARSE_SECONDS.
PARSE_HARD_LIMIT_SECONDS = 120

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".csv")
MAX_ROW_CHARS = 800

SCAN_MESSAGE = (
    "This PDF is a scan without text. Upload a version with selectable text."
)
TOO_LONG_MESSAGE = "This document is too long. Split it into smaller files."

# Separate from the default pool: a file that hangs a parser must not take
# threads away from the rest of the application.
_parsers = ThreadPoolExecutor(max_workers=4, thread_name_prefix="document-parser")


class DocumentError(BadRequestError):
    """A problem with the file itself. The message is safe to show to users."""

    def __init__(self, message: str, *, code: str = "invalid_document") -> None:
        super().__init__(message, code=code)


@dataclass
class Block:
    text: str
    page: Optional[int] = None
    is_heading: bool = False
    # Table rows are repeated whole or not at all when chunks overlap.
    is_row: bool = False


@dataclass
class ExtractedDocument:
    blocks: List[Block]
    page_count: Optional[int] = None


def file_extension(filename: str) -> str:
    return PurePosixPath(filename).suffix.lower()


def check_file(filename: str, data: bytes) -> str:
    """Return the extension if name, size and content all agree, else raise."""
    extension = file_extension(filename)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentError(
            "This file type is not supported. Upload a PDF, DOCX, TXT, MD or CSV file.",
            code="unsupported_file_type",
        )
    if not data:
        raise DocumentError("This file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentError(
            f"This file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.",
            code="file_too_large",
        )

    is_pdf = b"%PDF-" in data[:1024]
    is_zip = data.startswith(b"PK\x03\x04")
    if extension == ".pdf":
        matches = is_pdf
    elif extension == ".docx":
        matches = is_zip
        if is_zip:
            _check_docx_archive(data)
    else:
        matches = not is_zip and not data.startswith(b"%PDF-")
        if matches:
            _decode(data)
    if not matches:
        raise _mismatch(extension)
    return extension


async def extract_document(filename: str, data: bytes) -> ExtractedDocument:
    """Parse in a worker thread, within a time limit."""
    extension = await asyncio.to_thread(check_file, filename, data)
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(_parsers, _parse, extension, data),
            timeout=PARSE_HARD_LIMIT_SECONDS,
        )
    except asyncio.TimeoutError:
        raise _too_slow() from None


def _parse(extension: str, data: bytes) -> ExtractedDocument:
    budget = _Budget()
    if extension == ".pdf":
        document = _parse_pdf(data, budget)
    elif extension == ".docx":
        document = ExtractedDocument(_collect(_docx_blocks(data), budget))
    elif extension == ".csv":
        document = ExtractedDocument(_collect(_csv_blocks(_decode(data)), budget))
    elif extension == ".md":
        document = ExtractedDocument(_collect(_markdown_blocks(_decode(data)), budget))
    else:
        document = ExtractedDocument(_collect(_plain_blocks(_decode(data)), budget))
    if not document.blocks:
        raise DocumentError("No text was found in this file.")
    return document


class _Budget:
    """Stops a parse from inside: Python cannot kill a running thread."""

    def __init__(self) -> None:
        self.deadline = time.monotonic() + PARSE_SECONDS
        self.chars = 0

    def spend(self, text: str) -> None:
        self.chars += len(text)
        if self.chars > MAX_TEXT_CHARS:
            raise DocumentError(TOO_LONG_MESSAGE, code="document_too_long")
        if time.monotonic() > self.deadline:
            raise _too_slow()


def _collect(blocks: Iterator[Block], budget: _Budget) -> List[Block]:
    kept = []
    for block in blocks:
        budget.spend(block.text)
        block.text = _clean(block.text)
        if block.text:
            kept.append(block)
    return kept


def _clean(text: str) -> str:
    # Broken PDF fonts can yield lone surrogates, which MongoDB cannot store.
    text = text.encode("utf-8", "ignore").decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _too_slow() -> DocumentError:
    return DocumentError(
        "This file took too long to read. Try a smaller or simpler version.",
        code="document_timeout",
    )


def _mismatch(extension: str) -> DocumentError:
    return DocumentError(
        f"The content of this file does not match its {extension} extension.",
        code="unsupported_file_type",
    )


# --- PDF -------------------------------------------------------------------


def _parse_pdf(data: bytes, budget: _Budget) -> ExtractedDocument:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        encrypted = reader.is_encrypted
    except Exception as exc:
        raise DocumentError("This PDF is damaged and could not be opened.") from exc
    if encrypted:
        raise DocumentError(
            "This PDF is protected with a password. Upload a version without protection."
        )
    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise DocumentError("This PDF is damaged and could not be opened.") from exc
    if page_count > MAX_PAGES:
        raise DocumentError(
            f"This PDF has {page_count} pages. The limit is {MAX_PAGES}.",
            code="document_too_long",
        )

    blocks: List[Block] = []
    unreadable = 0
    for number in range(page_count):
        try:
            text = reader.pages[number].extract_text() or ""
        except Exception:
            unreadable += 1
            text = ""
        blocks.extend(_collect(_plain_blocks(text, page=number + 1), budget))
        budget.spend("")
    if not any(char.isalnum() for block in blocks for char in block.text):
        if unreadable:
            raise DocumentError("The text in this PDF could not be read.")
        raise DocumentError(SCAN_MESSAGE, code="scanned_pdf")
    return ExtractedDocument(blocks, page_count)


# --- DOCX ------------------------------------------------------------------


def _check_docx_archive(data: bytes) -> None:
    """Reject archives that would unpack to far more than they weigh.

    The declared sizes can be trusted here: zipfile never returns more bytes
    than an entry declares.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, ValueError, NotImplementedError) as exc:
        raise DocumentError("This Word file is damaged and could not be opened.") from exc
    if not any(entry.filename == "word/document.xml" for entry in entries):
        raise _mismatch(".docx")
    total = sum(entry.file_size for entry in entries)
    xml = sum(
        entry.file_size
        for entry in entries
        if entry.filename.lower().endswith((".xml", ".rels"))
    )
    if (
        len(entries) > MAX_DOCX_ENTRIES
        or total > MAX_DOCX_TOTAL_BYTES
        or xml > MAX_DOCX_XML_BYTES
    ):
        raise DocumentError(
            "This Word file is too large once unpacked.", code="file_too_large"
        )


def _docx_blocks(data: bytes) -> Iterator[Block]:
    import docx
    from docx.table import Table

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError("This Word file is damaged and could not be opened.") from exc
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            yield from _docx_rows(item)
            continue
        style = (item.style.name if item.style is not None else "") or ""
        yield Block(item.text, is_heading=style.startswith(("Heading", "Title")))


def _docx_rows(table) -> Iterator[Block]:
    for row in table.rows:
        cells: List[str] = []
        previous = None
        for cell in row.cells:
            # A merged cell is listed once for every column it covers.
            if cell._tc is not previous:
                cells.append(" ".join(cell.text.split()))
            previous = cell._tc
        if any(cells):
            yield Block(" | ".join(cells), is_row=True)


# --- Text, Markdown, CSV ---------------------------------------------------


_CONTROL = re.compile(r"[\x01-\x08\x0e-\x1f\x7f-\x9f]")


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    else:
        # cp1252 is what Excel on Windows writes when it does not use UTF-8.
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text and len(_CONTROL.findall(text)) <= len(text) * 0.01:
            return text
    raise DocumentError("This file does not contain readable text.", code="unsupported_file_type")


_NUMBERED_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)+\.?|(?:chapter|section|part|article|appendix)\s+[\dA-Z]+[.:]?)(?:\s+\S.*)?$",
    re.IGNORECASE,
)


def _looks_like_heading(line: str) -> bool:
    """Deliberately strict: a wrong heading splits a paragraph in two.

    Plain "1. Open the app" lines are not headings because numbered steps look
    exactly the same.
    """
    if not 3 <= len(line) <= 80 or line[-1] in ".,;?!" or not any(map(str.isalpha, line)):
        return False
    if _NUMBERED_HEADING.match(line):
        return not line[-1].isdigit() or len(line.split()) == 2
    letters = [char for char in line if char.isalpha()]
    return len(letters) >= 6 and line == line.upper() != line.lower()


def _plain_blocks(text: str, page: Optional[int] = None) -> Iterator[Block]:
    paragraph: List[str] = []
    for line in text.replace("\f", "\n").splitlines():
        if _looks_like_heading(line.strip()):
            if paragraph:
                yield Block("\n".join(paragraph), page)
                paragraph = []
            yield Block(line.strip(), page, is_heading=True)
        else:
            paragraph.append(line)
    if paragraph:
        yield Block("\n".join(paragraph), page)


def _markdown_blocks(text: str) -> Iterator[Block]:
    body: List[str] = []
    in_code = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        heading = None if in_code else re.match(r" {0,3}#{1,6}\s+(\S.*)", line)
        if heading:
            yield Block("\n".join(body))
            body = []
            title = heading.group(1).strip()
            yield Block(title.rstrip("#").rstrip() or title, is_heading=True)
        else:
            body.append(line)
    yield Block("\n".join(body))


def _csv_blocks(text: str) -> Iterator[Block]:
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    # The sniffer often misses doubled quotes, and they are the CSV standard.
    rows = csv.reader(io.StringIO(text, newline=""), dialect, doublequote=True)
    try:
        header: Optional[List[str]] = None
        for row in rows:
            if not any(cell.strip() for cell in row):
                continue
            if header is None:
                header = [cell.strip() for cell in row]
                # Kept as text so a file with only a header is still searchable.
                yield Block("Columns: " + ", ".join(filter(None, header)), is_row=True)
                continue
            yield from _csv_row(header, row)
    except csv.Error as exc:
        raise DocumentError("This CSV file could not be read.") from exc


def _csv_row(header: List[str], row: List[str]) -> Iterator[Block]:
    """One line per row as "column: value", split between fields if very long."""
    line = ""
    for index, raw in enumerate(row):
        value = " ".join(raw.split())
        if not value:
            continue
        name = (header[index] if index < len(header) else "") or f"Column {index + 1}"
        for part in _split_value(value, max(200, MAX_ROW_CHARS - len(name))):
            field = f"{name}: {part}"
            if line and len(line) + len(field) + 2 > MAX_ROW_CHARS:
                yield Block(line, is_row=True)
                line = ""
            line = f"{line}; {field}" if line else field
    if line:
        yield Block(line, is_row=True)


def _split_value(value: str, limit: int) -> Iterator[str]:
    while len(value) > limit:
        cut = value.rfind(" ", 0, limit + 1)
        cut = cut if cut > 0 else limit
        yield value[:cut]
        value = value[cut:].lstrip()
    yield value
