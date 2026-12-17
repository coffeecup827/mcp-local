from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
  """Typed runtime settings loaded from MCP_LOCAL_* environment variables."""

  model_config = SettingsConfigDict(
    env_prefix = "MCP_LOCAL_",
    env_file = ".env",
    extra = "ignore"
  )

  llm_base_url: str = "http://127.0.0.1:8080"
  llm_model: str = "Qwen3.5-4B"
  llm_timeout_seconds: float = 300.0
  llm_temperature: float = 0.6
  llm_top_p: float = 0.95
  llm_presence_penalty: float = 0.0
  llm_max_tokens: int = 8192
  llm_enable_thinking: bool = True
  log_level: str = "INFO"

  workspace_root: Path = Field(default_factory=Path.cwd)
  max_retries: int = Field(default=3, ge=1, le=5)
  max_context_chars: int = Field(default=90_000, ge=1_000)