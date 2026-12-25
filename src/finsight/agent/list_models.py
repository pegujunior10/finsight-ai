"""List the Gemini models your API key can use for text generation.

Usage:  python -m finsight.agent.list_models
"""
from google import genai

from finsight.config import load_config

load_config()  # loads .env
for m in genai.Client().models.list():
    actions = getattr(m, "supported_actions", None) or []
    if "generateContent" in actions:
        print(f"{m.name.removeprefix('models/'):40s} {m.display_name or ''}")
