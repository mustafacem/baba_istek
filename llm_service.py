import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_llm_response(messages):
    """
    Processes the conversation history using an LLM via OpenRouter.
    
    Args:
        messages (list): List of message dictionaries [{"role": "user", "content": "..."}].
        
    Returns:
        str: The LLM's response.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in environment variables.")

    # Initialize client for OpenRouter
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )

    try:
        completion = client.chat.completions.create(
            model="qwen/qwen3-8b", # Or any other model available on OpenRouter
            messages=messages
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return "Üzgünüm, şu anda isteğinizi işleyemiyorum."

if __name__ == "__main__":
    # Test the LLM service
    history = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
    response = get_llm_response(history)
    print("LLM Response:", response)
