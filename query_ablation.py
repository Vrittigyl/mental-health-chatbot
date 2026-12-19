import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from retrievers.book_retriever import HybridRetriever, clean_output_text
from retrievers.faiss_reddit_retriever import (
    load_training_data,
    build_faiss_index,
    find_similar_faiss
)
from summarizers.gemma_summarizer import GemmaSummarizer


def main():
    print("\n" + "=" * 70)
    print("  🌟 Mental Health Chatbot — Ablation Pipeline")
    print("  (Textbooks + Reddit + Gemma LLM)")
    print("  🧠 Query Analysis: DISABLED (ABLATION)")
    print("=" * 70)

    # ── Step 1: Load Knowledge Retriever (Textbooks) ──
    print("\n📚 Loading Knowledge Retriever (Textbooks)...")
    try:
        book_retriever = HybridRetriever()
        print("✅ Textbook Retriever loaded!\n")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return

    # ── Step 2: Load Reddit Q&A Data & Build FAISS Index ──
    print("💬 Loading Reddit Q&A Dataset & Building FAISS Index...")

    try:
        reddit_data = load_training_data()

        if reddit_data:
            print("🔧 Building FAISS index for Reddit dataset...")
            reddit_index = build_faiss_index(reddit_data)
            print("✅ Reddit Dataset & FAISS Index loaded!\n")
        else:
            reddit_index = None
            print("⚠️ Reddit Dataset is empty. Continuing without it.\n")

    except Exception as e:
        print(f"❌ Error loading Reddit data or building FAISS index: {e}")
        reddit_data = []
        reddit_index = None

    # ── Step 3: Load Summarizer (Gemma via Ollama) ──
    try:
        summarizer = GemmaSummarizer()
    except Exception as e:
        print(f"❌ Could not load Gemma summarizer: {e}")
        summarizer = None

    # ── Step 4: Interactive Chat Loop ──
    print("=" * 70)
    print("  Chatbot is ready! Type your question below.")
    print("  Press Enter on an empty line, or type 'quit' to exit.")
    print("=" * 70)

    while True:
        try:
            print("\n" + "-" * 70)
            user_input = input("  You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        # Exit on empty input or 'quit'
        if not user_input:
            print("\nGoodbye! 👋")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! 👋")
            break

        # ── A. Query Analysis REMOVED FOR ABLATION ──
        # No emotion extraction
        # No severity extraction
        # No cause extraction
        # No effect extraction
        # No intent/query analysis

        # ── B. Retrieve from Textbooks ──
        combined_contexts = []

        print("\n  🔍 Searching Textbooks...")

        book_results = book_retriever.retrieve_top_k(
            user_input,
            k=3,
            similarity_pool=10
        )

        if book_results:
            combined_contexts.append(
                "=== MEDICAL TEXTBOOK EXCERPTS ==="
            )

            for result in book_results:
                cleaned = clean_output_text(result["text"])

                combined_contexts.append(
                    f"[Textbook: {result['source']}]\n"
                    f"{cleaned}\n"
                )

        # ── C. Retrieve from Reddit Q&A (FAISS) ──
        if reddit_data and reddit_index is not None:

            print("  🔍 Searching Reddit Discussions (FAISS)...")

            query_emb = book_retriever.model.encode(user_input)

            reddit_results = find_similar_faiss(
                query_emb,
                reddit_index,
                reddit_data,
                top_k=3
            )

            if reddit_results:
                combined_contexts.append(
                    "=== REDDIT DISCUSSIONS ==="
                )

                for i, result in enumerate(reddit_results, 1):

                    q = result["question"]

                    ans = (
                        result["answers"][0]["answer"]
                        if result["answers"]
                        else "No answer available."
                    )

                    if len(ans) > 500:
                        ans = ans[:500] + "..."

                    print(f"\n  [Reddit Result {i}]")
                    print(f"  Disease: {result['disease']}")
                    print(f"  Question: {q}")
                    print(f"  Answer: {ans}")

                    combined_contexts.append(
                        f"[Reddit Discussion - {result['disease']}]\n"
                        f"Question: {q}\n"
                        f"Top Answer: {ans}\n"
                    )

        # ── D. Prepare Prompt for Gemma ──
        if not combined_contexts:
            print(
                "\n  🤖 Answer: "
                "I couldn't find any relevant information to answer that."
            )
            continue

        full_context_string = "\n".join(combined_contexts)

        # ── No Query Analysis Profile ──
        # The original enhanced_query contained:
        #   - Emotion
        #   - Severity
        #   - Cause
        #   - Effect
        #
        # These are intentionally removed for this ablation.

        enhanced_query = (
            f"{user_input}\n\n"
            "Instruction for AI: The user is seeking help. "
            "Use the provided context to answer their question. "
            "Write your response with deep empathy."
        )

        # ── E. Generate Answer with Gemma ──
        if summarizer:

            print("\n" + "=" * 70)
            print("  🤖 Answer:")
            print("=" * 70)
            print("  ", end="", flush=True)

            # Stream the response directly to the terminal
            try:

                for chunk in summarizer.summarize(
                    full_context_string,
                    query=enhanced_query
                ):
                    print(chunk, end="", flush=True)

                print()

            except Exception as e:
                print(f"\n❌ Streaming error: {e}")

            print("\n" + "=" * 70)

        else:
            print("\n  ⚠️ Summarizer not loaded.")


if __name__ == "__main__":
    main()