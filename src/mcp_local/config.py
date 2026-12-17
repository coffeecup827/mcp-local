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
  llm_temperature: float = 0.2
  llm_max_tokens: int = 4096
  llm_enable_thinking: bool = False
  log_level: str = "INFO"