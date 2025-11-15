# Simple interactive script to query LLaVA (text or local image) via Ollama.
# Usage examples:
#   - Text only:   What is in this picture?
#   - Image query: image:/Users/akshayvb/Desktop/photo.jpg
#   - Quit:        exit  OR  quit

import subprocess
import sys

# Try to import the Ollama Python client; if not present we'll use the CLI fallback.
try:
    import ollama
    from ollama._types import ResponseError
    HAS_OLLAMA_PY = True
except Exception:
    HAS_OLLAMA_PY = False
    ResponseError = Exception

MODEL_NAME = "llava"   # Ollama's LLaVA model name

def ask_with_python_client(prompt: str):
    """
    Send a chat request via the Python client.
    For image prompts we simply include the image path in the prompt string
    (Ollama/LLaVA interpret a filesystem path in the user message).
    """
    if not HAS_OLLAMA_PY:
        raise RuntimeError("ollama python client not installed")
    # Build the message list: system behavior + user prompt
    messages = [
        {"role": "system", "content": "You are an LLaVA visual assistant. Answer concisely."},
        {"role": "user", "content": prompt}
    ]
    # call the client
    return ollama.chat(model=MODEL_NAME, messages=messages)

def ask_with_cli(prompt: str):
    """
    Fallback using the Ollama CLI. Pass the prompt (including an image path if present).
    We use --no-stream to capture full output as text. (If your Ollama version differs,
    remove --no-stream or adapt as needed.)
    """
    cmd = ["ollama", "run", MODEL_NAME, "--prompt", prompt, "--no-stream"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        # raise an exception with stderr for better diagnostics
        raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
    return proc.stdout.strip()

def main():
    print("🖼️  LLaVA interactive (text or image).")
    print("Type text to ask a question, or prefix an image path with `image:`")
    print("Examples:")
    print("  What is in this picture?")
    print("  image:/Users/you/Desktop/photo.jpg")
    print("Type 'exit' or 'quit' to end.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye 👋")
            break

        # If the user typed image:/path, convert to prompt format accepted by LLaVA
        if user_input.startswith("image:"):
            image_path = user_input[len("image:"):].strip()
            # A friendly prompt that includes the image path
            prompt = f"Describe what's in this image and list notable objects: {image_path}"
        else:
            prompt = user_input

        # Try python client first (if available), otherwise CLI fallback
        try:
            if HAS_OLLAMA_PY:
                resp = ask_with_python_client(prompt)
                # The Python client returns a dict-like response; print content when available
                try:
                    print("\nLLaVA:", resp["message"]["content"], "\n")
                except Exception:
                    # fallback to printing raw response if structure differs
                    print("\nLLaVA (raw):", resp, "\n")
            else:
                out = ask_with_cli(prompt)
                print("\nLLaVA:", out, "\n")

        except ResponseError as e:
            # Common cause: model not found or server not running
            print("\nError from Ollama:", e)
            print("Check that Ollama is running and the model is installed:")
            print("  ollama list")
            print(f"If '{MODEL_NAME}' is missing, run: ollama pull {MODEL_NAME}\n")
        except RuntimeError as e:
            print("\nRuntime error:", e)
            print("Ensure 'ollama serve' is running and the model name is correct.\n")
        except Exception as e:
            print("\nUnexpected error:", e)
            print("You can also try running from the CLI directly:")
            print(f"  ollama run {MODEL_NAME}  # then type your prompt (include image path)\n")

if __name__ == "__main__":
    main()


# To run the file 
# > ollama run llava
# > python3 LLaVa.py
# > /Users/akshayvb/Desktop/LLaMa_LLaVa/image.png 