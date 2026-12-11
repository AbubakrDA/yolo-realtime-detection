"""Validated allow-listed remote commands and signed-by-hash weight updates."""

import hashlib
import hmac
import ipaddress
import os
import socket
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from yolo_rt.config import InferenceConfig
from yolo_rt.detector import Detector
from yolo_rt.iot.rules import RulesEngine
from yolo_rt.iot.schemas import Command, CommandAck

ALLOWED_COMMANDS = {
    "set_inference",
    "switch_model",
    "download_weights",
    "restart_pipeline",
    "reload_rules",
}


class OTACommandHandler:
    """Validate, execute, and acknowledge edge configuration commands."""

    def __init__(
        self,
        device_id: str,
        config: InferenceConfig,
        detector: Detector,
        rules_engine: RulesEngine,
        weights_dir: str | Path = "weights",
        model_allowlist: set[str] | None = None,
        allowed_download_hosts: set[str] | None = None,
        max_weight_bytes: int = 1_000_000_000,
        restart_callback: Callable[[], None] | None = None,
        reload_rules_callback: Callable[[], RulesEngine] | None = None,
    ) -> None:
        self.device_id = device_id
        self.config = config
        self.detector = detector
        self.rules_engine = rules_engine
        self.weights_dir = Path(weights_dir)
        self.model_allowlist = model_allowlist or {
            "yolo26n.pt",
            "yolo26s.pt",
            "yolo26m.pt",
            "yolo26l.pt",
            "yolo26x.pt",
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt",
        }
        self.allowed_download_hosts = {host.lower() for host in (allowed_download_hosts or set())}
        self.max_weight_bytes = max_weight_bytes
        self.restart_callback = restart_callback
        self.reload_rules_callback = reload_rules_callback

    def handle(self, payload: bytes | str | dict[str, Any]) -> CommandAck:
        """Validate and execute a command, always returning a success/error ack."""
        command_id = "unknown"
        try:
            command = (
                Command.model_validate_json(payload)
                if isinstance(payload, (bytes, str))
                else Command.model_validate(payload)
            )
            command_id = command.command_id
            if command.command not in ALLOWED_COMMANDS:
                raise ValueError(f"Command '{command.command}' is not allowed")
            message = self._execute(command)
            return CommandAck(
                command_id=command_id,
                device_id=self.device_id,
                status="success",
                message=message,
            )
        except (ValidationError, ValueError, OSError, RuntimeError, httpx.HTTPError) as error:
            return CommandAck(
                command_id=command_id,
                device_id=self.device_id,
                status="error",
                message=str(error)[:500],
            )

    def _execute(self, command: Command) -> str:
        parameters = command.parameters
        if command.command == "set_inference":
            allowed = {"confidence", "iou", "classes", "imgsz", "max_det", "half"}
            self._reject_unknown(parameters, allowed)
            self.config = InferenceConfig.model_validate({**self.config.model_dump(), **parameters})
            return "Inference configuration updated"
        if command.command == "switch_model":
            self._reject_unknown(parameters, {"model"})
            model_name = parameters.get("model")
            if not isinstance(model_name, str) or model_name not in self.model_allowlist:
                raise ValueError("Requested model is not in the model allow-list")
            self.detector = Detector(model_name)
            _ = self.detector.model
            self.config = self.config.model_copy(update={"model_path": model_name})
            return f"Switched model to {model_name}"
        if command.command == "download_weights":
            self._reject_unknown(parameters, {"url", "sha256", "filename"})
            path = self._download_weights(parameters)
            self.detector = Detector(path)
            _ = self.detector.model
            self.config = self.config.model_copy(update={"model_path": str(path)})
            return f"Installed and loaded weights {path.name}"
        if command.command == "restart_pipeline":
            self._reject_unknown(parameters, set())
            if self.restart_callback is None:
                raise RuntimeError("Pipeline restart is not configured")
            self.restart_callback()
            return "Pipeline restart requested"
        if command.command == "reload_rules":
            self._reject_unknown(parameters, {"rules"})
            if "rules" in parameters:
                raw_rules = parameters["rules"]
                if not isinstance(raw_rules, list):
                    raise ValueError("rules must be a list")
                from yolo_rt.iot.schemas import RuleDefinition

                self.rules_engine.replace_rules(
                    [RuleDefinition.model_validate(item) for item in raw_rules]
                )
            else:
                if self.reload_rules_callback is None:
                    raise RuntimeError("Rule reload is not configured")
                self.rules_engine = self.reload_rules_callback()
            return "Rules reloaded"
        raise ValueError(f"Unsupported command: {command.command}")

    def _download_weights(self, parameters: dict[str, Any]) -> Path:
        url = parameters.get("url")
        checksum = parameters.get("sha256")
        filename = parameters.get("filename")
        if not all(isinstance(value, str) for value in (url, checksum, filename)):
            raise ValueError("download_weights requires url, sha256, and filename strings")
        if len(checksum) != 64 or any(char not in "0123456789abcdefABCDEF" for char in checksum):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("Weight downloads require an HTTPS URL")
        try:
            address = ipaddress.ip_address(parsed.hostname)
        except ValueError:
            address = None
        if address and (address.is_private or address.is_loopback or address.is_link_local):
            raise ValueError("Private and local download addresses are not allowed")
        if not self.allowed_download_hosts:
            raise ValueError("Configure OTA_ALLOWED_HOSTS before enabling weight downloads")
        if parsed.hostname.lower() not in self.allowed_download_hosts:
            raise ValueError("Weight download host is not allowed")
        resolved_addresses = {
            entry[4][0] for entry in socket.getaddrinfo(parsed.hostname, parsed.port or 443)
        }
        if not resolved_addresses or any(
            not ipaddress.ip_address(address).is_global for address in resolved_addresses
        ):
            raise ValueError("Weight download host resolves to a private or non-public address")
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.lower().endswith(".pt"):
            raise ValueError("Weights filename must be a simple .pt filename")
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        target = self.weights_dir / safe_name
        digest = hashlib.sha256()
        total = 0
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.weights_dir, prefix=".ota-", suffix=".tmp", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                with httpx.stream("GET", url, timeout=30, follow_redirects=False) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(1024 * 1024):
                        total += len(chunk)
                        if total > self.max_weight_bytes:
                            raise ValueError("Weights file exceeds the configured size limit")
                        digest.update(chunk)
                        temporary.write(chunk)
            if not hmac.compare_digest(digest.hexdigest().lower(), checksum.lower()):
                raise ValueError("Downloaded weights SHA256 does not match")
            os.replace(temporary_path, target)
            return target
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _reject_unknown(parameters: dict[str, Any], allowed: set[str]) -> None:
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError(f"Unsupported command parameter(s): {', '.join(sorted(unknown))}")
