"""Schema-constrained local Ollama requests."""
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from jsonschema import ValidationError, validate

BASE_URL = "http://127.0.0.1:11434"
ROOT = Path(__file__).resolve().parents[1]
ALLOWED_MODELS = ("qwen3:8b", "qwen3:4b")


class OllamaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    model: str = "qwen3:8b"

    def __post_init__(self):
        if self.model not in ALLOWED_MODELS:
            raise ValueError("未知模型")


def _request(path, payload=None, timeout=5):
    request = Request(BASE_URL + path, headers={"Content-Type": "application/json"},
                      data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode())
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            return json.load(response)
    except (URLError, OSError, ValueError) as exc:
        raise OllamaError(f"Ollama {path} 调用失败：{exc}") from exc


def version():
    return _request("/api/version", timeout=2).get("version")


def ensure_service():
    try:
        current = version()
    except OllamaError:
        try:
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                 "-File", str(ROOT / "scripts" / "ensure-ollama.ps1")],
                cwd=ROOT, capture_output=True, check=True, timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            details = getattr(exc, "stderr", None)
            raise OllamaError(f"Ollama 启动失败：{details!r}" if details else f"Ollama 启动失败：{exc}") from exc
        current = version()
    if current != "0.40.19":
        raise OllamaError(f"Ollama 版本应为 0.40.19，实际为 {current}")


def chat(messages, schema, settings: Settings, *, max_tokens=384):
    ensure_service()
    raw = _request("/api/chat", {
        "model": settings.model, "messages": messages, "format": schema,
        "stream": False, "think": False, "keep_alive": "5m",
        "options": {"num_ctx": 4096, "temperature": 0, "num_predict": max_tokens},
    }, timeout=60)
    try:
        def reject_constant(token):
            raise ValueError(f"非法 JSON 常量 {token}")

        content = json.loads(raw["message"]["content"], parse_constant=reject_constant)
        validate(instance=content, schema=schema)
    except (ValueError, ValidationError, TypeError, KeyError) as exc:
        raise OllamaError(f"模型输出未通过 JSON 校验：{exc}") from exc
    duration = raw.get("eval_duration", 0) or 0
    count = raw.get("eval_count", 0) or 0
    return content, {"generation_s": duration / 1e9,
                     "tokens_per_s": count * 1e9 / duration if duration else None}


def model_metadata(settings: Settings):
    tag = next((tag for tag in _request("/api/tags").get("models", [])
                if tag["name"] == settings.model), None)
    if tag is None:
        raise OllamaError(f"本地权重缺失：{settings.model}")
    return {"name": settings.model, "digest": tag["digest"],
            "quantization": tag["details"]["quantization_level"]}


def current_settings():
    return Settings(os.environ.get("LAB_OLLAMA_MODEL", "qwen3:8b"))
