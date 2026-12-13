"""Environment and .env configuration loader for live LLM runs."""

import os
from pathlib import Path

from pydantic import BaseModel

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


class LlmConfig(BaseModel):
    """Connection settings for an OpenAI-compatible LLM endpoint."""

    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> "LlmConfig":
        if dotenv_path is not None:
            load_dotenv(dotenv_path)
        else:
            load_dotenv(Path(".env"))
            repo_env = Path(__file__).resolve().parent.parent / ".env"
            load_dotenv(repo_env)
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key or api_key == "your-openrouter-api-key-here":
            raise ValueError(
                "LLM_API_KEY is not set. Add your OpenRouter API key to .env first."
            )
        return cls(
            base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).strip(),
            api_key=api_key,
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL).strip(),
        )
