"""Paths, configuration, seeds, and experiment records.

Machine-specific caches are resolved at runtime. Dataset files and model weights
are not written into the repository. No function in this module reads or stores
credentials or remote notebook URLs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def cli_args() -> list[str]:
    """Arguments for a script, without the kernel connection file Jupyter injects.

    A notebook kernel's ``sys.argv`` contains ``-f`` and a ``kernel-*.json`` path.
    ``argparse`` treats that pair as an unknown script option and exits.
    """
    values = sys.argv[1:]
    cleaned: list[str] = []
    index = 0
    while index < len(values):
        token = values[index]
        if token == "-f" and index + 1 < len(values) and values[index + 1].endswith(".json"):
            index += 2
            continue
        cleaned.append(token)
        index += 1
    return cleaned
REGISTRY_COLUMNS = [
    "run_id",
    "name",
    "purpose",
    "phase",
    "config_path",
    "split",
    "dataset_repo",
    "dataset_revision",
    "model_id",
    "model_revision",
    "seed",
    "hardware",
    "status",
    "started_at",
    "finished_at",
    "runtime_sec",
    "predictions",
    "metrics",
    "principal_findings",
    "git_commit",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def default_cache_dir() -> Path:
    override = os.environ.get("TEXT_MINING_CACHE_DIR")
    if override:
        return Path(override)
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/cache")
    local = Path(r"D:\text_mining_cache")
    if local.exists():
        return local
    return Path.home() / ".cache" / "text_mining_project"


def configure_cache_env() -> Path:
    """Point Hugging Face caches at the project cache unless already set."""
    cache = default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    hf_home = cache / "hf"
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("MUSIQUE_DATA_DIR", str(cache / "musique"))
    return cache


def resolve_data_dir(configured: str | None = None) -> Path:
    if configured:
        return Path(configured)
    env = os.environ.get("MUSIQUE_DATA_DIR")
    if env:
        return Path(env)
    if Path("/kaggle/input").exists():
        candidates = sorted(Path("/kaggle/input").glob("**/musique_ans_v1.0_train.jsonl"))
        if candidates:
            return candidates[0].parent
    return Path(os.environ.get("MUSIQUE_DATA_DIR", default_cache_dir() / "musique"))


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    extends = raw.pop("extends", None)
    if extends:
        parent = load_config(config_path.parent / extends)
        return _deep_merge(parent, raw)
    return raw


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def dump_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def file_sha256(path: str | Path, limit_bytes: int | None = None) -> str:
    digest = hashlib.sha256()
    remaining = limit_bytes
    with Path(path).open("rb") as handle:
        while True:
            if remaining is not None and remaining <= 0:
                break
            chunk = handle.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest.hexdigest()


def set_seeds(seed: int) -> None:
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def git_info() -> dict[str, str | None]:
    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError:
            return None
        if completed.returncode != 0:
            return None
        return completed.stdout.strip() or None

    commit = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": None if dirty is None else str(bool(dirty)),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
    }


def _ram_bytes() -> dict[str, int | None]:
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total": int(status.ullTotalPhys), "available": int(status.ullAvailPhys)}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            number = rest.strip().split()[0]
            values[key] = int(number) * 1024
        return {"total": values.get("MemTotal"), "available": values.get("MemAvailable")}
    return {"total": None, "available": None}


def _disk_bytes(path: Path) -> dict[str, int | None]:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return {"total": None, "free": None}
    return {"total": usage.total, "free": usage.free}


def gpu_info() -> list[dict[str, Any]]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "total_vram_bytes": int(properties.total_memory),
                "capability": f"{properties.major}.{properties.minor}",
            }
        )
    return devices


def dependency_versions(extra: list[str] | None = None) -> dict[str, str]:
    modules = [
        "numpy",
        "pandas",
        "sklearn",
        "scipy",
        "yaml",
        "torch",
        "transformers",
        "sentence_transformers",
        "bitsandbytes",
        "rank_bm25",
        "huggingface_hub",
        "statsmodels",
        "pyarrow",
        "matplotlib",
    ]
    if extra:
        modules.extend(extra)
    versions = {"python": sys.version.split()[0]}
    for name in modules:
        try:
            module = __import__(name)
        except Exception as exc:  # ImportError and binary incompatibilities.
            versions[name] = f"unavailable ({type(exc).__name__})"
            continue
        versions[name] = str(getattr(module, "__version__", "installed"))
    try:
        import torch

        versions["cuda_compiled"] = str(torch.version.cuda)
        versions["cuda_available"] = str(torch.cuda.is_available())
    except Exception:
        versions["cuda_compiled"] = "unavailable"
        versions["cuda_available"] = "False"
    return versions


def environment_report(data_dir: Path | None = None) -> dict[str, Any]:
    configure_cache_env()
    data_path = data_dir or resolve_data_dir()
    train = data_path / "musique_ans_v1.0_train.jsonl"
    dev = data_path / "musique_ans_v1.0_dev.jsonl"
    ram = _ram_bytes()
    report = {
        "timestamp": utc_now(),
        "platform": platform.platform(),
        "python": sys.version,
        "dependencies": dependency_versions(),
        "gpus": gpu_info(),
        "ram_bytes": ram,
        "disk_bytes": {
            "repo": _disk_bytes(REPO_ROOT),
            "data": _disk_bytes(data_path if data_path.exists() else data_path.parent),
        },
        "dataset_files_present": {"train": train.exists(), "validation": dev.exists(), "data_dir": str(data_path)},
        "download_check": _download_check(),
        "quantized_inference": {
            "status": "not_run",
            "detail": "Run scripts/verify_environment.py --quant-smoke after selecting the reader revision.",
        },
        "git": git_info(),
        "residual_nondeterminism": [
            "Greedy decoding is used, but GPU reductions and some attention kernels can remain nondeterministic.",
            "bitsandbytes quantization kernels are not guaranteed to be bitwise deterministic across machines.",
            "Dense embedding matmuls can differ slightly across CPU and GPU.",
        ],
    }
    return report


def _download_check() -> dict[str, Any]:
    """A short unauthenticated reachability check. It does not log credentials."""
    try:
        import urllib.request

        request = urllib.request.Request(
            "https://huggingface.co/datasets/bdsaglam/musique/resolve/main/README.md",
            method="HEAD",
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            return {"huggingface_reachable": True, "status": int(response.status)}
    except Exception as exc:
        return {"huggingface_reachable": False, "error": type(exc).__name__}


def make_run_id(name: str, seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{name}_s{seed}"


def write_run_record(artifacts_dir: Path, record: dict[str, Any]) -> Path:
    path = artifacts_dir / "manifests" / "runs" / f"{record['run_id']}.json"
    dump_json(path, record)
    append_registry(REPO_ROOT / "research" / "experiment_registry.csv", record)
    return path


def append_registry(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    rows = [row for row in rows if row.get("run_id") != record.get("run_id")]
    flat = {column: _flatten(record.get(column)) for column in REGISTRY_COLUMNS}
    rows.append(flat)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _flatten(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def load_completed_keys(path: Path, key_fields: tuple[str, ...] = ("system", "question_id")) -> set[tuple[str, ...]]:
    completed = set()
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "completed":
                continue
            completed.add(tuple(str(row.get(field, "")) for field in key_fields))
    return completed


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
