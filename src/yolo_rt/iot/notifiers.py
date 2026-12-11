"""Optional asynchronous Telegram, SMTP, and generic webhook notifiers."""

import asyncio
import smtplib
from abc import ABC, abstractmethod
from email.message import EmailMessage
from typing import Any

import httpx
from loguru import logger

from yolo_rt.iot.schemas import EdgeEvent


class Notifier(ABC):
    """Common event notifier interface."""

    @abstractmethod
    async def notify(self, event: EdgeEvent, snapshot: bytes | None = None) -> None:
        """Deliver one event and optional JPEG snapshot."""


class TelegramNotifier(Notifier):
    """Send alert text and optional JPEG using python-telegram-bot."""

    def __init__(self, token: str, chat_id: str) -> None:
        if not token or not chat_id:
            raise ValueError("Telegram token and chat ID are required")
        self.token = token
        self.chat_id = chat_id

    async def notify(self, event: EdgeEvent, snapshot: bytes | None = None) -> None:
        """Send an event using the optional Telegram Bot library."""
        try:
            from telegram import Bot
        except ImportError as error:
            raise RuntimeError(
                "Telegram notifications require the optional python-telegram-bot package"
            ) from error
        text = _format_event(event)
        async with Bot(self.token) as bot:
            if snapshot:
                await bot.send_photo(
                    chat_id=self.chat_id,
                    photo=snapshot,
                    caption=text[:1024],
                )
            else:
                await bot.send_message(chat_id=self.chat_id, text=text)


class EmailNotifier(Notifier):
    """Send event notifications over configured SMTP."""

    def __init__(
        self,
        host: str,
        port: int,
        sender: str,
        recipient: str,
        username: str | None = None,
        password: str | None = None,
        start_tls: bool = True,
    ) -> None:
        self.host = host
        self.port = port
        self.sender = sender
        self.recipient = recipient
        self.username = username
        self.password = password
        self.start_tls = start_tls

    async def notify(self, event: EdgeEvent, snapshot: bytes | None = None) -> None:
        """Send an email without blocking the edge event loop."""
        message = EmailMessage()
        message["Subject"] = f"[{event.severity.upper()}] {event.event_type} at {event.camera_id}"
        message["From"] = self.sender
        message["To"] = self.recipient
        message.set_content(_format_event(event))
        if snapshot:
            message.add_attachment(snapshot, maintype="image", subtype="jpeg", filename="event.jpg")
        await asyncio.to_thread(self._send_sync, message)

    def _send_sync(self, message: EmailMessage) -> None:
        with smtplib.SMTP(self.host, self.port, timeout=15) as client:
            if self.start_tls:
                client.starttls()
            if self.username:
                client.login(self.username, self.password or "")
            client.send_message(message)


class WebhookNotifier(Notifier):
    """Post event JSON to a configured HTTPS webhook."""

    def __init__(self, url: str, secret: str | None = None, timeout: float = 10.0) -> None:
        if not url.startswith("https://"):
            raise ValueError("Webhook URLs must use HTTPS")
        self.url = url
        self.secret = secret
        self.timeout = timeout

    async def notify(self, event: EdgeEvent, snapshot: bytes | None = None) -> None:
        """Send a JSON webhook, adding a bounded snapshot only when configured."""
        payload: dict[str, Any] = event.model_dump(mode="json")
        if snapshot:
            import base64

            payload["snapshot_jpeg_base64"] = base64.b64encode(snapshot).decode("ascii")
        headers = {"Authorization": f"Bearer {self.secret}"} if self.secret else {}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.url, json=payload, headers=headers)
            response.raise_for_status()


class NotifierManager:
    """Fan out alerts and report individual notifier failures through loguru."""

    def __init__(self, notifiers: list[Notifier] | None = None) -> None:
        self.notifiers = notifiers or []

    async def notify(self, event: EdgeEvent, snapshot: bytes | None = None) -> None:
        """Attempt delivery to all configured notifiers."""
        results = await asyncio.gather(
            *(notifier.notify(event, snapshot) for notifier in self.notifiers),
            return_exceptions=True,
        )
        for notifier, result in zip(self.notifiers, results, strict=True):
            if isinstance(result, BaseException):
                logger.error("Notifier {} failed: {}", type(notifier).__name__, result)


def _format_event(event: EdgeEvent) -> str:
    """Create a concise human-readable alert string."""
    return (
        f"{event.severity.upper()}: {event.event_type}\n"
        f"Site/device/camera: {event.site}/{event.device_id}/{event.camera_id}\n"
        f"Rule: {event.rule_id}; class: {event.class_name or 'unknown'}; "
        f"track: {event.track_id if event.track_id is not None else 'n/a'}"
    )
