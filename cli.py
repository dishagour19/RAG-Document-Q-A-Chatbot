# terminal version: python cli.py ingest | python cli.py chat
import argparse

from src.ingest import build_index
from src.rag_chain import RAGPipeline


def run_ingest() -> None:
    n = build_index()
    print(f"Indexed {n} chunks. Ready to chat.")


def run_chat() -> None:
    rag = RAGPipeline()
    print("RAG chatbot ready. Type 'exit' to quit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        tokens, docs = rag.stream(question)
        print("Bot: ", end="", flush=True)
        for t in tokens:
            print(t, end="", flush=True)
        print("\n")
        sources = sorted({f"{d.metadata.get('source')} (p.{d.metadata.get('page', '-')})" for d in docs})
        print("Sources:", ", ".join(sources), "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Document Q&A chatbot")
    parser.add_argument("command", choices=["ingest", "chat"])
    args = parser.parse_args()
    run_ingest() if args.command == "ingest" else run_chat()


if __name__ == "__main__":
    main()
