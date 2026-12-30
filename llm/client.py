"""Small Gemini REST client: text generation and embeddings, with retries and clear errors."""
import os
import time
import tomllib

import requests

from config import settings

BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(RuntimeError):
    pass


def read_setting(name, default=""):
    """Look in environment variables first, then in .streamlit/secrets.toml."""
    if os.getenv(name):
        return os.environ[name]
    path = settings.PROJECT_ROOT / ".streamlit" / "secrets.toml"
    if path.exists():
        return tomllib.loads(path.read_text(encoding="utf-8-sig")).get(name, default)
    return default


class GeminiClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or read_setting("GEMINI_API_KEY")
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        self.model = read_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.embed_model = read_setting("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.total_tokens = 0

    def _post(self, url, body, attempts=4):
        for attempt in range(attempts):
            try:
                reply = requests.post(url, json=body, timeout=60,
                                      headers={"x-goog-api-key": self.api_key})
            except requests.RequestException as error:
                problem = f"network error: {type(error).__name__}"
            else:
                if reply.status_code == 200:
                    return reply.json()
                problem = f"HTTP {reply.status_code}: {reply.text[:300]}"
                if reply.status_code not in (429, 500, 502, 503, 504):
                    break  # retrying a bad key or bad request cannot help
            if attempt < attempts - 1:
                time.sleep(5 * 2 ** attempt)
        raise LLMError(f"Gemini request failed ({problem})")

    def generate(self, system, prompt, json_mode=False):
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if json_mode:
            body["generationConfig"] = {"responseMimeType": "application/json"}
        data = self._post(f"{BASE}/{self.model}:generateContent", body)
        self.total_tokens += data.get("usageMetadata", {}).get("totalTokenCount", 0)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError):
            raise LLMError("Gemini returned no answer (it may have been blocked).")
        if not text.strip():
            raise LLMError("Gemini returned an empty answer.")
        return text

    def embed(self, texts, batch_size=50):
        """Turn each text into a list of numbers that represents its meaning."""
        vectors = []
        name = f"models/{self.embed_model}"
        for start in range(0, len(texts), batch_size):
            body = {"requests": [{"model": name, "content": {"parts": [{"text": t}]}}
                                 for t in texts[start:start + batch_size]]}
            data = self._post(f"{BASE}/{self.embed_model}:batchEmbedContents", body)
            vectors += [item["values"] for item in data["embeddings"]]
        return vectors
