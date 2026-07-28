from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pypdf import PdfReader


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
)

client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
collection = client.get_or_create_collection(
    name="knowledge",
    embedding_function=embedding_function,
)


def _chunk_text(text: str) -> list[str]:
    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned_text):
        end = min(len(cleaned_text), start + CHUNK_SIZE)
        chunks.append(cleaned_text[start:end])
        if end >= len(cleaned_text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def _ingest_pdf(pdf_path: Path) -> None:
    reader = PdfReader(str(pdf_path))
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    ids: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk_number, chunk in enumerate(_chunk_text(page_text), start=1):
            documents.append(chunk)
            metadatas.append(
                {
                    "source": pdf_path.name,
                    "path": str(pdf_path),
                    "page": page_number,
                    "chunk": chunk_number,
                }
            )
            ids.append(f"{pdf_path.stem}-p{page_number}-c{chunk_number}")

    if documents:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)


def _seed_knowledge_base() -> None:
    if not DOCUMENTS_DIR.exists():
        return

    for pdf_path in DOCUMENTS_DIR.glob("*.pdf"):
        _ingest_pdf(pdf_path)


def search_knowledge(query: str) -> str:
    results = collection.query(query_texts=[query], n_results=3)
    documents = results.get("documents", [[]])
    metadatas = results.get("metadatas", [[]])

    if not documents or not documents[0]:
        return "No coursework content was found in the knowledge base."

    snippets: list[str] = []
    for index, document in enumerate(documents[0], start=1):
        metadata = metadatas[0][index - 1] if metadatas and metadatas[0] else {}
        source = metadata.get("source", "unknown source")
        page = metadata.get("page", "?")
        snippets.append(f"[{index}] {source} page {page}: {document}")

    return "\n\n".join(snippets)


_seed_knowledge_base()