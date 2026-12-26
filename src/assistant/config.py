"""Configuration models, YAML loader, and strict filesystem sandbox."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable

import yaml
from pydantic import BaseModel, Field


SYSTEM_BLOCKED_SEGMENTS = frozenset({
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
})

SENSITIVE_RELATIVE_SEGMENTS = SYSTEM_BLOCKED_SEGMENTS | {"appdata"}


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen2.5:3b"
    embed_model: str = "all-minilm"
    keep_alive: str = "15m"
    num_ctx: int = 2048
    num_predict: int = 220
    timeout_seconds: float = 120.0


class StorageConfig(BaseModel):
    db_path: str = "data/assistant.db"
    profile_path: str = "data/memory/profile.md"
    notes_dir: str = "data/notes"
    ignore_file: str = ".assistantignore"
    allowed_roots: list[str] = Field(default_factory=lambda: ["data/notes", "data/memory"])


class PrivacyConfig(BaseModel):
    offline_mode: bool = False
    confirm_web_queries: bool = True
    web_cache_ttl_hours: int = 24
    max_web_results: int = 3
    max_web_chars_per_page: int = 1500
    blocked_patterns: list[str] = Field(
        default_factory=lambda: [
            "C:\\Users",
            "C:/Users",
            "password",
            "secret",
            "api_key",
            "token",
        ]
    )


class VoiceConfig(BaseModel):
    enabled: bool = True
    model: str = "tiny.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    tts_enabled: bool = True
    tts_voice: str = "en_US-lessac-medium"
    voices_dir: str = "data/voices"
    tts_length_scale: float = 1.0


class PersonaConfig(BaseModel):
    name: str = ""
    style: str = "calm_copilot"


class RagConfig(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 150
    recall_k: int = 15
    top_k: int = 2
    min_cosine_sim: float = 0.34
    auto_watch: bool = True


class AssistantConfig(BaseModel):
    base_dir: Path = Path(".")
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    persona: PersonaConfig = Field(default_factory=PersonaConfig)
    rag: RagConfig = Field(default_factory=RagConfig)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p.resolve()
        return (self.base_dir / p).resolve()

    @property
    def resolved_db_path(self) -> Path:
        return self.resolve_path(self.storage.db_path)

    @property
    def resolved_profile_path(self) -> Path:
        return self.resolve_path(self.storage.profile_path)

    @property
    def resolved_notes_dir(self) -> Path:
        return self.resolve_path(self.storage.notes_dir)

    @property
    def resolved_ignore_file(self) -> Path:
        return self.resolve_path(self.storage.ignore_file)

    @property
    def resolved_voices_dir(self) -> Path:
        return self.resolve_path(self.voice.voices_dir)

    @property
    def resolved_allowed_roots(self) -> list[Path]:
        return [self.resolve_path(r) for r in self.storage.allowed_roots]


class PathSandbox:
    """Enforces that file operations only touch paths inside allowed_roots."""

    def __init__(self, allowed_roots: Iterable[Path]) -> None:
        self.allowed_roots = [r.resolve() for r in allowed_roots]

    def validate(self, target: str | Path) -> Path:
        resolved = Path(target).resolve()
        lowered_parts = {part.lower() for part in resolved.parts}
        blocked_hit = lowered_parts.intersection(SYSTEM_BLOCKED_SEGMENTS)
        if blocked_hit:
            raise PermissionError(
                f"Access blocked to protected system/credential path segment: {sorted(blocked_hit)}"
            )

        temp_root = Path(tempfile.gettempdir()).resolve()
        in_temp = False
        try:
            resolved.relative_to(temp_root)
            in_temp = True
        except ValueError:
            pass

        if "appdata" in lowered_parts and not in_temp:
            raise PermissionError("Access blocked to protected AppData directory.")

        for root in self.allowed_roots:
            try:
                rel = resolved.relative_to(root)
                rel_parts = {part.lower() for part in rel.parts}
                rel_hit = rel_parts.intersection(SENSITIVE_RELATIVE_SEGMENTS)
                if rel_hit:
                    raise PermissionError(
                        f"Access blocked to protected path segment inside root: {sorted(rel_hit)}"
                    )
                return resolved
            except ValueError:
                continue

        raise PermissionError(
            f"Path '{resolved}' is outside allowed_roots: {[str(r) for r in self.allowed_roots]}"
        )


def load_config(config_path: str | Path = "config.yaml") -> AssistantConfig:
    path = Path(config_path).resolve()
    base_dir = path.parent
    if not path.exists():
        example_path = base_dir / "config.example.yaml"
        if example_path.exists():
            path = example_path
        else:
            return AssistantConfig(base_dir=base_dir)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw["base_dir"] = base_dir
    return AssistantConfig.model_validate(raw)


def save_config(config: AssistantConfig, config_path: str | Path = "config.yaml") -> None:
    path = Path(config_path).resolve()
    payload = config.model_dump(exclude={"base_dir"})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
