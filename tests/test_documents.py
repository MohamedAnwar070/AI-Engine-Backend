"""Document upload: extraction, chunking, storage and embeddings.

Real: the parsers and MongoDB. Fake: the embedding provider.
"""

import io
import types
import zipfile

import docx
import httpx
import numpy as np
import openai
import pytest
from pypdf import PdfReader, PdfWriter

from app.core.errors import BadRequestError, NotFoundError
from app.documents import chunking, embeddings, extract, service
from app.documents.extract import Block, DocumentError, extract_document

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


def make_pdf(pages):
    """A minimal valid PDF. Each page is a list of lines; an empty list is a blank page."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        shown = "".join(
            "({}) Tj T* ".format(line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)"))
            for line in lines
        )
        stream = f"BT /F1 11 Tf 14 TL 50 780 Td {shown}ET" if lines else ""
        page_number = len(objects) + 1
        kids.append(f"{page_number} 0 R")
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_number + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def make_docx():
    document = docx.Document()
    document.add_heading("Travel policy", level=1)
    document.add_paragraph("Book flights two weeks ahead.")
    table = document.add_table(rows=2, cols=2)
    for cell, text in zip((c for row in table.rows for c in row.cells), ["City", "Limit", "Paris", "180"]):
        cell.text = text
    document.add_heading("Meals", level=2)
    document.add_paragraph("Meals are covered up to 40 euros.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


class FakeEmbedder:
    """Deterministic vectors: one dimension per topic, chosen by keyword."""

    def __init__(self, topics, model="fake-model", fail=False):
        self.model = model
        self.min_similarity = 0.5
        self.topics = topics
        self.fail = fail
        self.texts = []

    def _vector(self, text):
        vector = np.zeros(embeddings.DIMENSIONS, dtype=np.float32)
        for index, words in enumerate(self.topics, start=1):
            if any(word in text.lower() for word in words):
                vector[index] = 1
        if not vector.any():
            vector[0] = 1
        return vector / np.linalg.norm(vector)

    async def embed_documents(self, texts):
        if self.fail:
            raise embeddings.EmbeddingError("down")
        self.texts.extend(texts)
        return np.vstack([self._vector(text) for text in texts])

    async def embed_query(self, text):
        if self.fail:
            raise embeddings.EmbeddingError("down")
        return self._vector(text)

    async def close(self):
        pass


def use_embedders(monkeypatch, *embedders):
    async def fake(project_api_id):
        return list(embedders)

    monkeypatch.setattr(embeddings, "embedders_for_project", fake)


async def upload(project, filename, data, owner_id=None):
    document = await service.create_document(project, filename, data, owner_id)
    await service.process_document(document["document_id"], data)
    return await service.documents_collection.find_one({"document_id": document["document_id"]})


async def chunks_of(document_id):
    return await service.chunks_collection.find({"document_id": document_id}).sort("index", 1).to_list(None)


# --- Extraction ------------------------------------------------------------


async def test_pdf_keeps_pages_and_headings():
    data = make_pdf([["REFUND POLICY", "Refunds take 14 days."], ["Delivery is free."]])
    extracted = await extract_document("a.pdf", data)
    assert extracted.page_count == 2
    chunks = chunking.chunk_blocks(extracted.blocks)
    assert [(c.page, c.heading) for c in chunks] == [(1, "REFUND POLICY"), (2, "REFUND POLICY")]
    assert "Refunds take 14 days." in chunks[0].text


async def test_scanned_pdf_is_explained():
    with pytest.raises(DocumentError) as error:
        await extract_document("scan.pdf", make_pdf([[], []]))
    assert error.value.message == (
        "This PDF is a scan without text. Upload a version with selectable text."
    )


async def test_encrypted_pdf_is_rejected():
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf([["secret"]]))))
    writer.encrypt("password")
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(DocumentError, match="password"):
        await extract_document("locked.pdf", buffer.getvalue())


async def test_docx_paragraphs_headings_and_tables():
    extracted = await extract_document("travel.docx", make_docx())
    chunks = chunking.chunk_blocks(extracted.blocks)
    assert [c.heading for c in chunks] == ["Travel policy", "Meals"]
    assert "Book flights" in chunks[0].text and "Paris | 180" in chunks[0].text


async def test_docx_zip_bomb_is_rejected():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b" " * (extract.MAX_DOCX_XML_BYTES + 1))
    assert len(buffer.getvalue()) < 100_000
    with pytest.raises(DocumentError, match="too large once unpacked"):
        await extract_document("bomb.docx", buffer.getvalue())


async def test_markdown_headings_ignore_code_fences():
    text = "# Guide\n## Install\nRun it.\n```\n# not a heading\n```\n## Use\nOpen it."
    chunks = chunking.chunk_blocks((await extract_document("g.md", text.encode())).blocks)
    assert [c.heading for c in chunks] == ["Install", "Use"]
    assert chunks[0].text.startswith("Guide\nInstall")
    assert "# not a heading" in chunks[0].text


async def test_text_encodings():
    for encoding in ("utf-8", "utf-16", "cp1252"):
        extracted = await extract_document("t.txt", "Café prices".encode(encoding))
        assert extracted.blocks[0].text == "Café prices"


async def test_csv_rows_keep_column_names_in_every_chunk():
    rows = [f'P{i};"Lamp ""{i}""; brass";{i * 10}' for i in range(100)]
    data = "\n".join(["Code;Product;Price", *rows]).encode()
    chunks = chunking.chunk_blocks((await extract_document("p.csv", data)).blocks)
    assert len(chunks) > 3
    assert 'Code: P7; Product: Lamp "7"; brass; Price: 70' in chunks[0].text
    for chunk in chunks:
        assert all(line.startswith(("Columns: ", "Code: ")) for line in chunk.text.splitlines())


async def test_csv_very_long_row_is_split_with_names():
    data = ("Id,Notes\n1," + "word " * 600).encode()
    blocks = (await extract_document("n.csv", data)).blocks
    assert len(blocks) > 3
    assert all(b.text.startswith("Notes: word") for b in blocks[2:])


@pytest.mark.parametrize(
    "filename, data",
    [
        ("tool.exe", b"MZ"),
        ("noextension", b"hello"),
        ("fake.pdf", b"just text"),
        ("fake.docx", b"just text"),
        ("renamed.txt", b"%PDF-1.4 something"),
        ("image.txt", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
        ("empty.txt", b""),
    ],
)
async def test_wrong_files_are_rejected(filename, data):
    with pytest.raises(BadRequestError):
        await extract_document(filename, data)


async def test_size_page_and_time_limits(monkeypatch):
    with pytest.raises(DocumentError, match="10 MB"):
        extract.check_file("a.txt", b"a" * (extract.MAX_FILE_BYTES + 1))
    monkeypatch.setattr(extract, "MAX_PAGES", 2)
    with pytest.raises(DocumentError, match="3 pages"):
        await extract_document("a.pdf", make_pdf([["a"], ["b"], ["c"]]))
    monkeypatch.setattr(extract, "PARSE_SECONDS", -1)
    with pytest.raises(DocumentError, match="too long to read"):
        await extract_document("a.txt", b"hello")


# --- Chunking --------------------------------------------------------------


async def test_chunks_overlap_and_never_cut_words():
    words = [f"word{i}" for i in range(1000)]
    chunks = chunking.chunk_blocks([Block(" ".join(words), page=4)])
    assert len(chunks) > 5
    allowed = set(words)
    for before, after in zip(chunks, chunks[1:]):
        shared = set(before.text.split()) & set(after.text.split())
        assert 50 <= len(" ".join(shared)) <= chunking.OVERLAP_CHARS
    for chunk in chunks:
        assert set(chunk.text.split()) <= allowed
        assert len(chunk.text) <= chunking.CHUNK_CHARS + chunking.OVERLAP_CHARS
        assert chunk.page == 4
    assert {w for c in chunks for w in c.text.split()} == allowed


async def test_text_without_spaces_is_split_and_kept():
    text = "返品は購入から三十日以内に限ります。" * 200
    chunks = chunking.chunk_blocks([Block(text)])
    assert len(chunks) > 3
    assert all(len(c.text) <= chunking.CHUNK_CHARS + chunking.OVERLAP_CHARS for c in chunks)


# --- Storage ---------------------------------------------------------------


async def test_upload_becomes_ready_with_vectors(engine, monkeypatch):
    await service.ensure_document_indexes()
    embedder = FakeEmbedder([["refund"]])
    use_embedders(monkeypatch, embedder)
    data = make_pdf([["REFUND POLICY", "Money back in 14 days."]])
    document = await upload("docs-ready", "../../etc/policy.pdf", data)
    assert (document["status"], document["filename"]) == ("ready", "policy.pdf")
    assert (document["page_count"], document["chunk_count"]) == (1, 1)
    assert document["embedding_model"] == "fake-model"
    [chunk] = await chunks_of(document["document_id"])
    assert len(chunk["embedding"]) == embeddings.DIMENSIONS * 4
    assert embedder.texts == [f"policy.pdf > REFUND POLICY\n{chunk['text']}"]


async def test_duplicates_are_per_owner_and_failed_uploads_can_be_retried(engine, monkeypatch):
    await service.ensure_document_indexes()
    use_embedders(monkeypatch)
    data = b"The same text."
    await upload("docs-dup", "a.txt", data)
    with pytest.raises(BadRequestError, match='already been uploaded as "a.txt"'):
        await service.create_document("docs-dup", "b.txt", data)
    await service.create_document("docs-dup", "a.txt", data, owner_id="ana")
    await service.fail_stuck_documents()
    assert (await upload("docs-dup", "a.txt", data, owner_id="ana"))["status"] == "ready"


async def test_failure_leaves_no_chunks(engine, monkeypatch):
    use_embedders(monkeypatch)
    store = service._store_chunks

    async def store_then_break(*args):
        await store(*args)
        raise RuntimeError("connection lost")

    monkeypatch.setattr(service, "_store_chunks", store_then_break)
    document = await upload("docs-fail", "a.txt", b"Some text")
    assert document["status"] == "failed"
    assert "connection lost" not in document["error"]
    assert await chunks_of(document["document_id"]) == []


async def test_scan_and_chunk_limit_are_recorded_as_failures(engine, monkeypatch):
    use_embedders(monkeypatch)
    scan = await upload("docs-fail", "scan.pdf", make_pdf([[]]))
    assert (scan["status"], scan["error"]) == ("failed", extract.SCAN_MESSAGE)
    monkeypatch.setattr(service, "MAX_CHUNKS", 1)
    long = await upload("docs-fail", "long.txt", b"many words here " * 200)
    assert (long["status"], long["error"]) == ("failed", extract.TOO_LONG_MESSAGE)


async def test_document_deleted_while_processing_leaves_nothing(engine, monkeypatch):
    use_embedders(monkeypatch)
    store = service._store_chunks

    async def delete_then_store(document, *args):
        await service.delete_document("docs-race", document["document_id"], owner_id=None)
        await store(document, *args)

    monkeypatch.setattr(service, "_store_chunks", delete_then_store)
    created = await service.create_document("docs-race", "a.txt", b"Some text")
    await service.process_document(created["document_id"], b"Some text")
    assert await service.list_documents("docs-race") == []
    assert await chunks_of(created["document_id"]) == []


async def test_embedding_outage_falls_back_to_keywords(engine, monkeypatch):
    use_embedders(monkeypatch, FakeEmbedder([], fail=True))
    document = await upload("docs-outage", "a.txt", b"Some text")
    assert (document["status"], document["embedding_model"]) == ("ready", None)


async def test_list_and_delete_respect_the_owner(engine, monkeypatch):
    use_embedders(monkeypatch)
    project = "docs-list"
    assert not await service.has_searchable_documents(project, "ana")
    shared = await upload(project, "shared.txt", b"shared")
    ana = await upload(project, "ana.txt", b"ana", "ana")
    ben = await upload(project, "ben.txt", b"ben", "ben")

    async def names(*args, **kwargs):
        return {d["filename"] for d in await service.list_documents(project, *args, **kwargs)}

    assert await names() == {"shared.txt"}
    assert await names("ana") == {"shared.txt", "ana.txt"}
    assert await names("ana", include_shared=False) == {"ana.txt"}
    for document in (shared, ben):
        with pytest.raises(NotFoundError):
            await service.delete_document(project, document["document_id"], owner_id="ana")
    await service.delete_document(project, ana["document_id"], owner_id="ana")
    assert await chunks_of(ana["document_id"]) == []
    assert await service.has_searchable_documents(project, "ana")
    with pytest.raises(ValueError):
        await service.create_document(project, "x.txt", b"x", owner_id=" ")
    assert await service.delete_project_documents(project) == 2
    assert await service.chunks_collection.count_documents({"project_api_id": project}) == 0


# --- Embedder --------------------------------------------------------------


class FakeClient:
    """Stands in for AsyncOpenAI; raises the queued errors first."""

    def __init__(self, errors=(), merge=False):
        self.errors = list(errors)
        self.merge = merge
        self.calls = []
        self.embeddings = types.SimpleNamespace(create=self.create)

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        count = 1 if self.merge else len(kwargs["input"])
        vector = [3.0, 4.0] + [0.0] * (kwargs["dimensions"] - 2)
        return types.SimpleNamespace(data=[types.SimpleNamespace(embedding=vector)] * count)


def rate_limit(code=None):
    response = httpx.Response(429, request=httpx.Request("POST", "http://test"))
    return openai.RateLimitError("slow down", response=response, body={"code": code})


def embedder_with(client):
    return embeddings.Embedder("m", api_key="k", client=client, backoff_seconds=0)


async def test_embedder_batches_normalises_and_retries():
    client = FakeClient([rate_limit(), rate_limit()])
    vectors = await embedder_with(client).embed_documents(["x"] * 130)
    assert vectors.shape == (130, 768) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert [len(call["input"]) for call in client.calls] == [64, 64, 64, 64, 2]


async def test_embedder_gives_up():
    with pytest.raises(embeddings.EmbeddingError):
        await embedder_with(FakeClient([rate_limit()] * 9)).embed_query("x")
    client = FakeClient([rate_limit("insufficient_quota")])
    with pytest.raises(embeddings.EmbeddingError):
        await embedder_with(client).embed_documents(["x"])
    assert len(client.calls) == 1


async def test_embedder_handles_merged_batches():
    vectors = await embedder_with(FakeClient(merge=True)).embed_documents(["a", "b", "c"])
    assert vectors.shape == (3, 768)


async def test_embedder_choice_by_provider():
    def provider(name, **extra):
        return {"provider": name, "model": "x", "api_key_env": "TEST_EMBED_KEY", **extra}

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TEST_EMBED_KEY", "key")
        gemini = embeddings.build_embedder(provider("gemini"))
        custom = embeddings.build_embedder(
            provider("openai", base_url="https://proxy.test/v1/chat/completions")
        )
        assert gemini.model == "gemini-embedding-2"
        assert "generativelanguage" in str(gemini._client.base_url)
        assert custom.model == "text-embedding-3-small"
        assert str(custom._client.base_url) == "https://proxy.test/v1/"
        assert embeddings.build_embedder(provider("groq")) is None
    assert embeddings.build_embedder({"provider": "openai", "model": "x"}) is None
