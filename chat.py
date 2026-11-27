"""Backend chat window in the terminal.

    python chat.py                   # chat with the full pipeline
    python chat.py --show-chunks     # also print what the retriever returned
    python chat.py --top-k 3 --mode vector
"""
from __future__ import annotations

import argparse
import uuid

from rag.config import get_settings
from rag.pipeline import RAGPipeline
from rag.tracing import TRACING_ENABLED, flush, langfuse


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the RAG pipeline")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--mode", choices=["vector", "agentic"])
    parser.add_argument("--show-chunks", action="store_true")
    args = parser.parse_args()

    settings = get_settings(top_k=args.top_k, retrieval_mode=args.mode)
    pipeline = RAGPipeline(settings)
    session = f"chat-{uuid.uuid4().hex[:8]}"
    print(f"RAG chat  (mode={settings.retrieval_mode}, top_k={settings.top_k}, "
          f"Langfuse={'on' if TRACING_ENABLED else 'off'})  - type 'exit' to quit\n")

    try:
        while True:
            question = input("you > ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            result = pipeline.ask(question, tags=["chat"], session_id=session)
            if args.show_chunks:
                print(f"\n  queries: {result.queries}")
                for c in result.chunks:
                    print(f"  #{c.rank} {c.chunk_id}  sim={c.similarity}  relevance={c.relevance}")
            print(f"\nbot > {result.answer}\n")
            if TRACING_ENABLED and result.trace_id:
                print(f"  trace: {langfuse().get_trace_url(trace_id=result.trace_id)}\n")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        flush()


if __name__ == "__main__":
    main()
