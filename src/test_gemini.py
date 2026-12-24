
import os
from google import genai

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing.")

client = genai.Client(api_key=api_key)

response = client.interactions.create(
    model="gemini-3.8-flash",
    input=(
        "You are the AI engine for ODDLY INFINITE. "
        "Reply exactly: ODDLY INFINITE ENGINE CONNECTED."
    ),
    store=False,
)

print(response.output_text)
