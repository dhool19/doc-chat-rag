from pathlib import Path
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import re
from paperlayer import parse
import unicodedata
from langchain_community.document_loaders import PDFPlumberLoader

from config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    PERSIST_DIRECTORY,
)


def clean_text(text: str) -> str:
    text = unicodedata.normalize(
        "NFKC", text
    )  # normalization form compatibility composition

    replacements = {
        "\u2018": "'",
        "\u2019": "'",  # ' ' → '
        "\u201c": '"',
        "\u201d": '"',  # " " → "
        "\u2013": "-",
        "\u2014": "-",  # – — → -
        "\u00a0": " ",  # nbsp → space
        "\u2026": "...",  # … → ...
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_docs():
    pdf_dir = Path(DATA_DIR)
    if not pdf_dir.exists():
        raise FileNotFoundError(f"Data directory {pdf_dir} does not exist.")

    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF file found in {DATA_DIR}.")

    docs = []
    for pdf in pdf_files:
        print(f" Loading: {pdf.name}")
        parsed = parse(str(pdf))

        for block in parsed.blocks:
            if block.type not in ("paragraph", "list", "table", "heading"):
                continue
            if not block.text or not block.text.strip():
                continue

            cleaned = clean_text(block.text)
            if not cleaned:
                continue

            metadata = {
                "source": pdf.name,
                "page": block.page,
                "type": block.type,
            }

            if block.type == "heading" and block.level:
                metadata["level"] = block.level

            docs.append(Document(page_content=cleaned, metadata=metadata))

            for warning in parsed.warnings:
                print(f"Warning: {warning}")

    return docs


def chunk_by_section(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    sections = []
    current_path = []
    current_texts = []
    current_meta = {}

    for doc in docs:
        if doc.metadata.get("type") == "heading":
            if current_texts:
                sections.append(
                    {
                        "path": " > ".join(current_path) if current_path else "",
                        "text": "\n\n".join(current_texts),
                        "meta": current_meta,
                    }
                )
            level = doc.metadata.get("level", 1)
            current_path = current_path[: level - 1] + [doc.page_content]
            current_texts = []
            current_meta = {
                "source": doc.metadata.get("source"),
                "heading_path": " > ".join(current_path),
            }
        else:
            current_texts.append(doc.page_content)
            if not current_meta:
                current_meta = {
                    "source": doc.metadata.get("source"),
                    "page": doc.metadata.get("page"),
                }

    if current_texts:
        sections.append(
            {
                "path": " > ".join(current_path) if current_path else "",
                "text": "\n\n".join(current_texts),
                "meta": current_meta,
            }
        )

    chunks = []
    for section in sections:
        if len(section["text"]) <= CHUNK_SIZE:
            content = (
                f"{section['path']}\n\n{section['text']}"
                if section["path"]
                else section["text"]
            )
            chunks.append(Document(page_content=content, metadata=section["meta"]))
        else:
            sub_texts = text_splitter.split_text(section["text"])
            for sub in sub_texts:
                content = f"{section['path']}\n\n{sub}" if section["path"] else sub
                chunks.append(Document(page_content=content, metadata=section["meta"]))

    return chunks


def build_vector_store():
    documents = load_docs()
    print(f"Loaded docs {len(documents)} pages.")

    splits = chunk_by_section(documents)
    print(f"Produced {len(splits)} chunks.")

    client = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection: {COLLECTION_NAME}")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = Chroma.from_documents(
        documents=splits,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )

    print(
        f"Vectors store saved to {PERSIST_DIRECTORY} and {vector_store._collection.count()} vectors. "
    )


if __name__ == "__main__":
    build_vector_store()
