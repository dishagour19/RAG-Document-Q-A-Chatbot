# load documents, split, embed and save the FAISS index
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def find_files(folder: Path = config.DATA_DIR) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )


def load_documents(paths: Iterable[Path]) -> list[Document]:
    docs: list[Document] = []
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix in {".txt", ".md"}:
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            continue
        loaded = loader.load()
        for d in loaded:
            d.metadata["source"] = path.name
        docs.extend(loaded)
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def build_index(paths: Iterable[Path] | None = None) -> int:
    paths = list(paths) if paths is not None else find_files()
    if not paths:
        raise FileNotFoundError(
            f"No supported documents found. Add PDF/TXT/MD files to '{config.DATA_DIR}'."
        )

    docs = load_documents(paths)
    chunks = split_documents(docs)
    if not chunks:
        raise ValueError("Documents were loaded but no text could be extracted.")

    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(config.INDEX_DIR))
    return len(chunks)
