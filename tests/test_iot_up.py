"""Local demo environment bootstrap behavior."""

from pathlib import Path

from scripts.iot_up import SECRET_KEYS, ensure_demo_env


def test_demo_env_generates_missing_secrets_without_duplicates(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("API_KEY=provided-value\nCUSTOM_VALUE=keep\n", encoding="utf-8")

    ensure_demo_env(env_path)
    first_values = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in env_path.read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith("#")
    }
    ensure_demo_env(env_path)
    lines = env_path.read_text(encoding="utf-8").splitlines()
    keys = [line.split("=", 1)[0] for line in lines if "=" in line and not line.startswith("#")]

    assert first_values["API_KEY"] == "provided-value"
    assert first_values["CUSTOM_VALUE"] == "keep"
    assert all(first_values[key] for key in SECRET_KEYS)
    assert len(keys) == len(set(keys))
