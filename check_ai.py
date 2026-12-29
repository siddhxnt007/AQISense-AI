"""
check_ai.py - run this in your project folder:   python check_ai.py
It tells you exactly why the Gemini AI is not answering.
"""
import os
import sys
from pathlib import Path

print("Python being used :", sys.executable)
print("Project folder    :", Path(__file__).resolve().parent)

here = Path(__file__).resolve().parent
print("Files starting with .env here:", [p.name for p in here.glob(".env*")] or "NONE")

try:
    from google import genai  # noqa: F401
    print("google-genai      : installed")
except ImportError:
    print("google-genai      : NOT installed  ->  run: pip install google-genai")

try:
    import Assistant
except Exception as error:
    sys.exit(f"Could not import assistant.py: {error}")

print("assistant.py file :", Assistant.__file__)
if not hasattr(Assistant, "load_config"):
    sys.exit("This assistant.py is an OLD version. Replace it with the newest one.")

key = os.getenv("GEMINI_API_KEY", "")
print("API key found     :", bool(key), f"(length {len(key)}, starts with '{key[:4]}')" if key else "")
print("Provider chosen   :", Assistant.PROVIDER, "|", Assistant.CONFIG_NOTE)

if Assistant.PROVIDER == "none":
    sys.exit("\nNo key found. Create a file named exactly  .env  in the folder above containing:\n"
             "GEMINI_API_KEY=your_key_here")

print("\nCalling Gemini...")
answer = Assistant.ask_llm("Reply with the single word: ok")
if answer:
    print("SUCCESS - Gemini replied:", answer)
else:
    print("FAILED. Reason:", Assistant.LAST_ERROR)
