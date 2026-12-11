# retrieval + Llama 3 answer chain
from __future__ import annotations

from typing import Iterator

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

import config
from src.ingest import get_embeddings

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant that answers questions using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the provided documents."
Be concise and accurate.

Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source', 'unknown')} | page {d.metadata.get('page', '-')}]\n{d.page_content}"
        for d in docs
    )


class RAGPipeline:
    def __init__(self) -> None:
        if not (config.INDEX_DIR / "index.faiss").exists():
            raise FileNotFoundError(
                "FAISS index not found. Run `python cli.py ingest` first."
            )
        self.vectorstore = FAISS.load_local(
            str(config.INDEX_DIR),
            get_embeddings(),
            allow_dangerous_deserialization=True,  # index is created locally by this app
        )
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})
        self.llm = ChatOllama(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
        self.chain = PROMPT | self.llm | StrOutputParser()

    def retrieve(self, question: str) -> list[Document]:
        return self.retriever.invoke(question)

    def ask(self, question: str) -> tuple[str, list[Document]]:
        docs = self.retrieve(question)
        answer = self.chain.invoke({"context": format_docs(docs), "question": question})
        return answer, docs

    def stream(self, question: str) -> tuple[Iterator[str], list[Document]]:
        docs = self.retrieve(question)
        tokens = self.chain.stream({"context": format_docs(docs), "question": question})
        return tokens, docs
