import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from retrievers.book_retriever import HybridRetriever, clean_output_text
from summarizers.gemma_summarizer import GemmaSummarizer
from query_analysis import analyze_query


def main():

    print("\n" + "=" * 70)
    print("  🌟 Mental Health Chatbot — Ablation Pipeline")
    print("  Emotion/Cause/Severity + Textbooks + Gemma")
    print("  Reddit Dataset: DISABLED")
    print("=" * 70)

    # ==============================================================
    # 1. LOAD TEXTBOOK RETRIEVER
    # ==============================================================

    print("\n📚 Loading Knowledge Retriever (Textbooks)...")

    try:
        book_retriever = HybridRetriever()
        print("✅ Textbook Retriever loaded!")

    except FileNotFoundError as e:
        print(f"❌ Error loading textbook retriever: {e}")
        return

    except Exception as e:
        print(f"❌ Unexpected error loading textbook retriever: {e}")
        return

    # ==============================================================
    # 2. LOAD GEMMA SUMMARIZER
    # ==============================================================

    print("\n🤖 Loading Gemma Summarizer...")

    try:
        summarizer = GemmaSummarizer()

        if summarizer.model_name:
            print("✅ Gemma Summarizer loaded!")
        else:
            print("⚠️ Ollama is not running.")

    except Exception as e:
        print(f"❌ Could not load Gemma summarizer: {e}")
        summarizer = None

    # ==============================================================
    # 3. START CHAT LOOP
    # ==============================================================

    print("\n" + "=" * 70)
    print("  Chatbot is ready!")
    print("  Type your question below.")
    print("  Type 'quit' to exit.")
    print("=" * 70)

    while True:

        # ----------------------------------------------------------
        # Get user input
        # ----------------------------------------------------------

        try:
            print("\n" + "-" * 70)
            user_input = input("  You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        if not user_input:
            print("\nGoodbye! 👋")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! 👋")
            break

        # ==========================================================
        # 4. QUERY ANALYSIS
        # ==========================================================

        print("\n🧠 Analyzing user query...")

        try:
            analysis = analyze_query(user_input)

        except Exception as e:
            print(f"⚠️ Query analysis failed: {e}")

            analysis = {
                "emotion": None,
                "severity": None,
                "cause": [],
                "effect": []
            }

        # ----------------------------------------------------------
        # Display analysis
        # ----------------------------------------------------------

        print("\n" + "-" * 70)
        print("  QUERY ANALYSIS")
        print("-" * 70)

        emotion = analysis.get("emotion")
        severity = analysis.get("severity")
        cause = analysis.get("cause")
        effect = analysis.get("effect")

        print(
            f"  Emotion  : "
            f"{emotion if emotion else 'Not detected'}"
        )

        print(
            f"  Severity : "
            f"{severity if severity else 'Not detected'}"
        )

        if cause:
            print(f"  Cause    : {', '.join(cause)}")
        else:
            print("  Cause    : Not detected")

        if effect:
            print(f"  Effect   : {', '.join(effect)}")
        else:
            print("  Effect   : Not detected")

        # ==========================================================
        # 5. TEXTBOOK RETRIEVAL
        # ==========================================================

        print("\n🔍 Searching Textbooks...")

        combined_contexts = []

        try:

            book_results = book_retriever.retrieve_top_k(
                user_input,
                k=3,
                similarity_pool=10
            )

        except Exception as e:

            print(f"❌ Textbook retrieval failed: {e}")
            book_results = []

        # ----------------------------------------------------------
        # Add textbook passages to context
        # ----------------------------------------------------------

        if book_results:

            print(
                f"✅ Retrieved {len(book_results)} "
                f"relevant textbook passages."
            )

            combined_contexts.append(
                "=== MEDICAL TEXTBOOK EXCERPTS ==="
            )

            for i, result in enumerate(book_results, start=1):

                cleaned_text = clean_output_text(
                    result["text"]
                )

                source = result.get(
                    "source",
                    "Unknown textbook"
                )

                combined_contexts.append(
                    f"[Textbook Passage {i}: {source}]\n"
                    f"{cleaned_text}\n"
                )

        else:

            print("⚠️ No relevant textbook passages found.")

        # ==========================================================
        # 6. REDDIT RETRIEVAL
        # ==========================================================
        #
        # INTENTIONALLY REMOVED FOR ABLATION STUDY
        #
        # No:
        #   - Reddit dataset loading
        #   - Reddit embeddings
        #   - Reddit similarity search
        #   - Reddit context
        #
        # ==========================================================

        print("\n🚫 Reddit retrieval: DISABLED")
        print("   Ablation configuration uses textbook knowledge only.")

        # ==========================================================
        # 7. CHECK CONTEXT
        # ==========================================================

        if not combined_contexts:

            print(
                "\n🤖 Answer: "
                "I couldn't find relevant information "
                "in the available textbook knowledge."
            )

            continue

        full_context_string = "\n".join(
            combined_contexts
        )

        # ==========================================================
        # 8. BUILD ENHANCED QUERY
        # ==========================================================

        enhanced_query = (
            f"User Question:\n"
            f"{user_input}\n\n"
            f"[User's Current Mental State Profile]"
        )

        if emotion:
            enhanced_query += (
                f"\n- Emotion Detected: {emotion}"
            )

        if severity:
            enhanced_query += (
                f"\n- Severity Level: {severity}"
            )

        if cause:
            enhanced_query += (
                f"\n- Potential Cause: "
                f"{', '.join(cause)}"
            )

        if effect:
            enhanced_query += (
                f"\n- Resulting Effect: "
                f"{', '.join(effect)}"
            )

        enhanced_query += (
            "\n\n"
            "Instruction for AI:\n"
            "The user is seeking mental health information. "
            "Use the provided medical textbook context to "
            "answer the user's question. "
            "Consider the user's detected emotion, severity, "
            "cause, and effect when formulating the response. "
            "Do not use information from outside the provided "
            "context. "
            "If the context is insufficient, clearly state "
            "that the available information is insufficient."
        )

        # ==========================================================
        # 9. GENERATE ANSWER USING GEMMA
        # ==========================================================

        if summarizer and summarizer.model_name:

            print("\n" + "=" * 70)
            print("  🤖 GEMMA ANSWER")
            print("=" * 70)

            try:

                for chunk in summarizer.summarize(
                    full_context_string,
                    query=enhanced_query
                ):
                    print(chunk, end="", flush=True)

                print()

            except Exception as e:

                print(
                    f"\n❌ Error during Gemma generation: {e}"
                )

            print("=" * 70)

        else:

            print(
                "\n⚠️ Gemma summarizer is unavailable."
            )


if __name__ == "__main__":
    main()