"""Best-effort device telemetry and research power-meter import helpers."""

import csv
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil
from loguru import logger


def temperature_c() -> float | None:
    """Return the first available system temperature reading."""
    try:
        readings = psutil.sensors_temperatures()
    except (AttributeError, OSError):
        return None
    for entries in readings.values():
        for entry in entries:
            if entry.current is not None:
                return float(entry.current)
    return None


def gpu_percent() -> float | None:
    """Read GPU utilization through NVIDIA management bindings when installed."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    except pynvml.NVMLError as error:
        logger.debug("GPU telemetry unavailable: {}", error)
        return None


def health_snapshot() -> dict[str, float | None]:
    """Collect CPU, RAM, GPU, and temperature readings."""
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": float(psutil.cpu_percent(interval=None)),
        "gpu_percent": gpu_percent(),
        "ram_used_mb": memory.used / (1024 * 1024),
        "ram_percent": float(memory.percent),
        "temperature_c": temperature_c(),
    }


def parse_tegrastats_line(line: str) -> dict[str, float | None]:
    """Parse common Jetson tegrastats power and utilization fields."""
    power_match = re.search(r"(?:POM_5V_IN|VDD_IN)\s+(\d+)mW", line)
    gpu_match = re.search(r"GR3D_FREQ\s+(\d+)%", line)
    return {
        "power_mw": float(power_match.group(1)) if power_match else None,
        "gpu_percent": float(gpu_match.group(1)) if gpu_match else None,
    }


def sample_tegrastats(seconds: int = 5) -> dict[str, float | None]:
    """Sample Jetson aggregate power/utilization for a bounded duration."""
    executable = shutil.which("tegrastats")
    if not executable:
        return {"power_mw": None, "gpu_percent": None}
    try:
        result = subprocess.run(
            [executable, "--interval", "1000", "--count", str(max(seconds, 1))],
            check=True,
            capture_output=True,
            text=True,
            timeout=max(seconds, 1) + 10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Unable to sample tegrastats: {}", error)
        return {"power_mw": None, "gpu_percent": None}
    samples = [parse_tegrastats_line(line) for line in result.stdout.splitlines()]
    powers = [item["power_mw"] for item in samples if item["power_mw"] is not None]
    gpu = [item["gpu_percent"] for item in samples if item["gpu_percent"] is not None]
    return {
        "power_mw": sum(powers) / len(powers) if powers else None,
        "gpu_percent": sum(gpu) / len(gpu) if gpu else None,
    }


def import_power_csv(path: str | Path) -> list[dict[str, Any]]:
    """Load timestamped INA219 or USB power-meter CSV rows."""
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or "timestamp" not in rows[0]:
        raise ValueError("Power CSV must contain at least one row and a timestamp column")
    return rows
