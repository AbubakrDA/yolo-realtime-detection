"""Bootstrap local-only IoT demo credentials and start the Compose stack."""

import os
import secrets
import subprocess
import sys
from pathlib import Path

SECRET_KEYS = (
    "API_KEY",
    "INFLUX_TOKEN",
    "INFLUX_PASSWORD",
    "GRAFANA_PASSWORD",
)


def ensure_demo_env(path: Path = Path(".env")) -> None:
    """Create missing local secrets without overwriting existing .env values."""
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    configured = {
        line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip()
        for line in lines
        if "=" in line and not line.lstrip().startswith("#")
    }
    defaults = {
        "INFLUX_USERNAME": "iot-admin",
        "INFLUX_ORG": "vision-lab",
        "INFLUX_BUCKET": "vision",
        "MQTT_HOST": "mosquitto",
        "API_RATE_LIMIT": "120",
    }
    for key in (*SECRET_KEYS, *defaults):
        value = configured.get(key)
        if not value:
            value = secrets.token_urlsafe(32) if key in SECRET_KEYS else defaults[key]
            matching_line = next(
                (
                    index
                    for index, line in enumerate(lines)
                    if "=" in line
                    and not line.lstrip().startswith("#")
                    and line.split("=", 1)[0].strip() == key
                ),
                None,
            )
            if matching_line is None:
                lines.append(f"{key}={value}")
            else:
                lines[matching_line] = f"{key}={value}"
            configured[key] = value
    path.write_text(
        "\n".join(
            ["# Local demo credentials. Keep this file private and out of version control.", *lines]
        ).rstrip()
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Generate absent demo credentials and launch Docker Compose."""
    root = Path(__file__).resolve().parents[1]
    ensure_demo_env(root / ".env")
    if "--prepare-only" in sys.argv:
        return
    command = [
        "docker",
        "compose",
        "-f",
        "docker-compose.iot.yml",
        "up",
        "--build",
        "-d",
    ]
    subprocess.run(command, check=True, env=os.environ.copy(), cwd=root)
    print("IoT stack started. Open http://localhost:8501 and select Devices or Events.")


if __name__ == "__main__":
    main()
