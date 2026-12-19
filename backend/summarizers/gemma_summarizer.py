"""
Gemma Summarizer (via Ollama)
=============================

Connects to the local Ollama instance running on your Mac.
This is lightning fast because Ollama handles the quantization and Metal GPU acceleration!
"""

import json
import urllib.request
import urllib.error

# The exact name of the model you downloaded in Ollama. 
# Typical names are "gemma", "gemma:2b", or "gemma:7b". 
OLLAMA_MODEL_NAME = "gemma3:4b" 


class GemmaSummarizer:
    def __init__(self, model_name: str = OLLAMA_MODEL_NAME):
        self.model_name = model_name
        self._check_ollama()

    def _check_ollama(self):
        print(f"\n{'='*60}")
        print(f"  Connecting to local Ollama API")
        print(f"  Model: {self.model_name}")
        print(f"{'='*60}")
        
        try:
            # Simple check to see if Ollama is running
            req = urllib.request.Request("http://localhost:11434/")
            urllib.request.urlopen(req, timeout=2)
            print("  ✅ Successfully connected to Ollama!")
            print(f"{'='*60}\n")
        except urllib.error.URLError:
            print("  ❌ Could not connect to Ollama.")
            print("  ⚠️ Make sure the Ollama app is open and running on your Mac!")
            print(f"{'='*60}\n")
            self.model_name = None

    def summarize(self, context_text: str, query: str = "", history_text: str = "") -> str:
        if not self.model_name:
            yield "❌ Ollama is not running."
            return

        # Instruct prompt format
        prompt = (
            "You are a compassionate and helpful mental health support assistant. "
            "Answer the user's question using the provided context. "
            "Prioritize reliable medical textbook information over Reddit opinions.\n\n"

            f"Context:\n{context_text}\n\n"
        )
        if history_text and history_text.strip():
            prompt += f"Previous Conversation History (same thread):\n{history_text.strip()}\n\n"

        prompt += (
            f"User's Question:\n{query}\n\n"

            "Response Guidelines:\n"
            "- Keep the response concise, around 100-150 words.\n"
            "- Use simple, natural and conversational language.\n"
            "- Address the user's main concern directly.\n"
            "- Be empathetic without excessive reassurance.\n"
            "- Give 1-2 practical suggestions when relevant.\n"
            "- Avoid unnecessary medical terminology.\n"
            "- Do not repeat information unnecessarily.\n"
            "- Never diagnose or make unsupported medical claims.\n"
            "- If the context is insufficient, acknowledge it.\n"
            "- Recommend professional help when appropriate.\n"
            "- Avoid headings and bullet points unless necessary.\n"
            "- Do not add generic introductions or conclusions.\n\n"

            "Write a concise, helpful response suitable for a real conversation."
        )

        print("\n  [Summarizer] Asking Ollama for the answer...")

        try:
            url = "http://localhost:11434/api/generate"
            data = json.dumps({
                "model": self.model_name,
                "prompt": prompt,
                "stream": True,  # Stream the response token-by-token!
                "options": {
                    "num_predict": 200,
                    "temperature": 0.5
                }
            }).encode('utf-8')

            req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
            
            # Timeout set to 60 seconds so it doesn't freeze forever
            with urllib.request.urlopen(req, timeout=60) as response:
                for line in response:
                    if line:
                        chunk = json.loads(line.decode('utf-8'))
                        if "response" in chunk:
                            yield chunk["response"]

        except urllib.error.URLError as e:
            yield f"❌ Error connecting to Ollama: {e.reason}"
        except TimeoutError:
            yield "\n\n⚠️ Ollama took too long to respond (timeout). It might be downloading the model or struggling to process the context."
        except Exception as e:
            yield f"❌ Error during generation: {e}"
