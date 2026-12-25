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
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name") for m in resp.json().get("models", [])]
                return {"running": True, "models": models}
        except Exception as exc:
            return {"running": False, "models": [], "error": str(exc)}

    def running_models(self) -> list[dict]:
        """Return currently loaded Ollama models and processor allocation (/api/ps)."""
        try:
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/ps")
                resp.raise_for_status()
                return [
                    {
                        "name": m.get("name"),
                        "size_vram": m.get("size_vram", 0),
                        "size": m.get("size", 0),
                    }
                    for m in resp.json().get("models", [])
                ]
        except Exception:
            return []

    def warmup(self) -> None:
        """Best-effort preload of the local chat model into RAM/VRAM at configured num_ctx."""
        try:
            with httpx.Client(timeout=10.0, trust_env=False) as client:
                client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.config.chat_model,
                        "messages": [],
                        "keep_alive": self.config.keep_alive,
                        "options": {"num_ctx": self.config.num_ctx},
                    },
                )
        except Exception:
            pass

    def _chat_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> dict:
        return {
            "model": model or self.config.chat_model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_ctx": self.config.num_ctx,
                "num_predict": self.config.num_predict,
                "temperature": temperature,
            },
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
    ) -> str:
        payload = self._chat_payload(messages, stream=False, model=model, temperature=temperature)
        try:
            with httpx.Client(timeout=self.config.timeout_seconds, trust_env=False) as client:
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
        payload = self._chat_payload(messages, stream=True, model=model, temperature=temperature)
        try:
            with httpx.Client(timeout=self.config.timeout_seconds, trust_env=False) as client:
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
        """Compute float32 normalized embedding vector for a single text."""
        return self.embed_batch([text], model=model, keep_alive=keep_alive)[0]

    def embed_batch(
        self,
        texts: list[str],
        model: str | None = None,
        keep_alive: str | None = None,
        batch_size: int = 32,
    ) -> list[np.ndarray]:
        """Compute float32 normalized embedding vectors in batches via Ollama /api/embed."""
        if not texts:
            return []
        target_model = model or self.config.embed_model
        ka = keep_alive if keep_alive is not None else self.config.keep_alive
        vectors: list[np.ndarray] = []

        def _normalize(raw_vec: list[float]) -> np.ndarray:
            vec = np.asarray(raw_vec, dtype=np.float32)
            norm = np.linalg.norm(vec)
            return vec / norm if norm > 0 else vec

        try:
            with httpx.Client(timeout=120.0, trust_env=False) as client:
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    resp = client.post(
                        f"{self.base_url}/api/embed",
                        json={"model": target_model, "input": batch, "keep_alive": ka},
                    )
                    if resp.status_code == 404:
                        # Fallback for older Ollama servers using /api/embeddings
                        for item in batch:
                            single = client.post(
                                f"{self.base_url}/api/embeddings",
                                json={"model": target_model, "prompt": item, "keep_alive": ka},
                            )
                            single.raise_for_status()
                            vectors.append(_normalize(single.json()["embedding"]))
                        continue

                    resp.raise_for_status()
                    data = resp.json()
                    raw_list = data.get("embeddings")
                    if raw_list is None:
                        raw_list = [data["embedding"]]
                    for raw_vec in raw_list:
                        vectors.append(_normalize(raw_vec))
            return vectors
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Embedding request failed at {self.base_url}: {exc}"
            ) from exc
