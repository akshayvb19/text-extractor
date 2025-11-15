# A fully commented, interactive example of using the LLaMA model with Ollama in Python.
#
# This script allows you to chat with a locally running LLaMA model (like llama2 or any other model you've pulled with Ollama).

# Import the Ollama Python client package
# This package communicates with the local Ollama server (running on port 11434)
import ollama


def run_llama():
    """
    Starts an interactive chat session with the LLaMA model using Ollama.
    The user can type messages, receive AI responses, and exit by typing 'exit' or 'quit'.
    """

    # Display a welcome message when the program starts
    print("🦙 Welcome to your local LLaMA chat!")
    print("Type 'exit' or 'quit' to end the session.\n")

    # Start an infinite loop to continuously take user input
    while True:
        # Prompt the user for input
        user_input = input("🧑 You: ")

        # Check if the user wants to exit the chat
        if user_input.lower() in ["exit", "quit"]:
            # Display a goodbye message and break the loop to end the chat
            print("👋 Goodbye! Thanks for chatting with LLaMA.")
            break

        # Try to send the user's message to the Ollama model and get a response
        try:
            # The `ollama.chat()` method sends a conversation to the model
            # It expects a list of "messages" that represent the conversation so far
            response = ollama.chat(
                model="llama2",  # Model name (must be pulled with `ollama pull llama2`)
                messages=[
                    # The "system" message defines the model's behavior and tone
                    {"role": "system", "content": "you are a helpful chef"},

                    # The "user" message is what the user just typed
                    {"role": "user", "content": user_input},
                ],
            )

            # The response returned by Ollama is a dictionary
            # We print the model’s reply from `response["message"]["content"]`
            print("\n🤖 LLaMA:", response["message"]["content"], "\n")

        # Handle specific Ollama-related errors
        except ollama.ResponseError as e:
            # This usually happens when the model is not found or Ollama isn’t running
            print("⚠️ Error from Ollama:", e)
            print("💡 Hint: Make sure you've pulled the model with this command:")
            print("    ollama pull llama2\n")
            # Exit the loop since we can't continue without a valid model
            break

        # Handle any unexpected Python errors
        except Exception as e:
            print("❌ Unexpected error:", e)
            break

if __name__ == "__main__":
    run_llama()


# To run the file 
# > ollama run 
# > python3 LLaVa.py