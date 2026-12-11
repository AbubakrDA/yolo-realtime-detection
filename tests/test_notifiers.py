"""Optional notifier fan-out and transport contract tests."""

import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from yolo_rt.iot.notifiers import (
    EmailNotifier,
    Notifier,
    NotifierManager,
    TelegramNotifier,
    WebhookNotifier,
)
from yolo_rt.iot.schemas import EdgeEvent


class FakeNotifier(Notifier):
    def __init__(self, fails=False):
        self.fails = fails
        self.called = False

    async def notify(self, event, snapshot=None):
        self.called = True
        if self.fails:
            raise RuntimeError("expected test failure")


def _event() -> EdgeEvent:
    return EdgeEvent(
        site="lab",
        device_id="edge-1",
        camera_id="cam-1",
        event_type="zone_intrusion",
        rule_id="zone",
        capture_timestamp=datetime.now(UTC),
    )


def test_notifier_manager_attempts_every_target() -> None:
    successful = FakeNotifier()
    failing = FakeNotifier(fails=True)
    asyncio.run(NotifierManager([successful, failing]).notify(_event()))
    assert successful.called and failing.called


def test_webhook_requires_tls_and_posts_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        WebhookNotifier("http://insecure.example/hook")
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            return None

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, json, headers):
            calls.append((url, json, headers))
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    notifier = WebhookNotifier("https://alerts.example/hook", secret="token")
    asyncio.run(notifier.notify(_event(), b"snapshot"))
    assert calls[0][2]["Authorization"] == "Bearer token"
    assert calls[0][1]["snapshot_jpeg_base64"]


def test_telegram_dependency_and_email_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import telegram  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="optional"):
            asyncio.run(TelegramNotifier("token", "chat").notify(_event()))

    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            sent.append(("connect", host, port, timeout))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def starttls(self):
            sent.append(("tls",))

        def login(self, username, password):
            sent.append(("login", username, password))

        def send_message(self, message):
            sent.append(("send", message["Subject"]))

    monkeypatch.setattr("smtplib.SMTP", FakeSMTP)
    notifier = EmailNotifier(
        "smtp.example",
        587,
        "from@example.test",
        "to@example.test",
        username="user",
        password="secret",
    )
    asyncio.run(notifier.notify(_event(), b"jpeg"))
    assert ("tls",) in sent
    assert ("login", "user", "secret") in sent
    assert sent[-1][0] == "send"


def test_notifier_manager_loads_enabled_environment_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat")
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_FROM", raising=False)
    monkeypatch.delenv("SMTP_TO", raising=False)
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://alerts.example/hook")

    manager = NotifierManager.from_environment()

    assert [type(notifier) for notifier in manager.notifiers] == [
        TelegramNotifier,
        WebhookNotifier,
    ]


def test_notifier_manager_rejects_partial_smtp_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setenv("SMTP_HOST", "smtp.example")
    monkeypatch.delenv("SMTP_FROM", raising=False)
    monkeypatch.delenv("SMTP_TO", raising=False)

    with pytest.raises(ValueError, match="SMTP_HOST, SMTP_FROM, and SMTP_TO"):
        NotifierManager.from_environment()
