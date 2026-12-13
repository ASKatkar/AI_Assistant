"""Local Ollama HTTP client for chat completions and embeddings."""

from __future__ import annotations

import json
from typing import Iterator

import httpx
import numpy as np

from assistant.config import OllamaConfig


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama daemon cannot be reached or model is missing."""


class OllamaClient:
    def __init__(self, config: OllamaConfig) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")

    def health(self) -> dict:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name") for m in resp.json().get("models", [])]
                return {"running": True, "models": models}
        except Exception as exc:
            return {"running": False, "models": [], "error": str(exc)}

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": model or self.config.chat_model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_ctx": self.config.num_ctx,
                "temperature": temperature,
            },
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data.get("message", {}).get("content", "").strip()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Could not reach Ollama at {self.base_url} ({exc}). "
                "Start Ollama and ensure the model is pulled."
            ) from exc

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        payload = {
            "model": model or self.config.chat_model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_ctx": self.config.num_ctx,
                "temperature": temperature,
            },
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Could not stream from Ollama at {self.base_url} ({exc})."
            ) from exc

    def embed(
        self,
        text: str,
        model: str | None = None,
        keep_alive: str | None = None,
    ) -> np.ndarray:
        """Compute float32 normalized embedding vector for text."""
        target_model = model or self.config.embed_model
        ka = keep_alive if keep_alive is not None else self.config.keep_alive
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": target_model, "input": text, "keep_alive": ka},
                )
                if resp.status_code == 404:
                    # Fallback for older Ollama servers using /api/embeddings
                    resp = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": target_model, "prompt": text, "keep_alive": ka},
                    )
                resp.raise_for_status()
                data = resp.json()
                raw_vec = data["embeddings"][0] if "embeddings" in data else data["embedding"]
                vec = np.asarray(raw_vec, dtype=np.float32)
                norm = np.linalg.norm(vec)
                return vec / norm if norm > 0 else vec
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Embedding request failed at {self.base_url}: {exc}"
            ) from exc
