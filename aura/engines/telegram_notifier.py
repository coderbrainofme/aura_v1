"""Telegram notifier for Aura signals/trades."""
from __future__ import annotations

from typing import Optional

try:
    import requests
except ImportError:  # pragma: no cover - optional dependency
    requests = None  # type: ignore

from aura.core.config import get_settings


class TelegramNotifier:
    """Send formatted messages to a Telegram chat."""

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None) -> None:
        cfg = get_settings().telegram
        self.bot_token = bot_token or cfg.bot_token
        self.chat_id = chat_id or cfg.chat_id
        self.parse_mode = cfg.parse_mode

    def send_message(self, text: str) -> None:
        if requests is None:
            raise ImportError("requests is required for TelegramNotifier; pip install requests")
        if not self.bot_token or not self.chat_id:
            raise ValueError("Telegram bot_token and chat_id must be set before sending messages.")
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": text, "parse_mode": self.parse_mode}
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()


__all__ = ["TelegramNotifier"]
