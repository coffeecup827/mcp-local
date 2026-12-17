import logging
import sys

_LOG_LEVELS: dict[str, int] = {
  "DEBUG": logging.DEBUG,
  "INFO": logging.INFO,
  "WARNING": logging.WARNING,
  "ERROR": logging.ERROR,
  "CRITICAL": logging.CRITICAL,
}

def logger_config(level: str = "INFO") -> None:
  """Configure root logging strictly to stderr so stdout stays pure JSON-RPC."""
  resolvedLogLevel = _LOG_LEVELS.get(level.upper(), logging.INFO)

  logging.basicConfig(
    level=resolvedLogLevel,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stderr,
    force=True
  )