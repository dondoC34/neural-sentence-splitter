"""Single-file binary serialization (.safetensors and .pt/.bin), versioned run folders, and latest checkpoint discovery."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import safe_open, save_file
from transformers import AutoConfig, AutoModelForTokenClassification, PreTrainedModel

from nssp.config import get_default_models_dir

logger = logging.getLogger(__name__)

SUPPORTED_BINARY_EXTENSIONS = (".safetensors", ".pt", ".bin")


def get_hf_cache_dir() -> Path:
    """Return the active HuggingFace Hub cache directory."""
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        return Path(hf_hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def load_pretrained_cache_first(loader_cls: Any, backbone: str, **kwargs: Any) -> Any:
    """Load a HuggingFace artifact (`AutoConfig`, `AutoTokenizer`, `AutoModel*`) cache-first.

    1. Tries `local_files_only=True` first (zero network latency, works offline).
    2. If missing from local cache, falls back to downloading from HuggingFace Hub.
    3. If both fail, raises `RuntimeError` with actionable instructions (cache path, local folder, or internet).
    """
    try:
        return loader_cls.from_pretrained(backbone, local_files_only=True, **kwargs)
    except (OSError, ValueError):
        logger.info(
            "'%s' (%s) not found in local cache; downloading from HuggingFace Hub...",
            backbone,
            loader_cls.__name__,
        )

    try:
        return loader_cls.from_pretrained(backbone, local_files_only=False, **kwargs)
    except Exception as exc:
        cache_dir = get_hf_cache_dir()
        raise RuntimeError(
            f"Unable to load '{backbone}' via {loader_cls.__name__} from local cache or HuggingFace Hub.\n"
            f"- Check your internet connection and verify the model ID '{backbone}' on https://huggingface.co.\n"
            f"- Or download the model manually and either:\n"
            f"    1. Pass the local model directory path directly as `backbone`, or\n"
            f"    2. Populate the HuggingFace cache at: {cache_dir} (overridable via HF_HOME / HF_HUB_CACHE).\n"
            f"Original error: {exc}"
        ) from exc


def sanitize_backbone_name(backbone: str) -> str:
    """Sanitize a HuggingFace backbone name (e.g. 'answerdotai/ModernBERT-base') for filesystem paths."""
    cleaned = backbone.strip().replace("/", "__").replace("\\", "__")
    return re.sub(r"[^a-zA-Z0-9._\-]+", "_", cleaned)


def build_model_run_dir(
    models_dir: str | Path,
    backbone: str,
    timestamp: datetime | None = None,
) -> Path:
    """Create a timestamped model run subfolder: `models/{YYYY-mm-dd-HH-MM}_{backbone}`.

    Uses `-` instead of `:` between hours and minutes for cross-platform (Windows) compatibility.
    """
    ts = (timestamp or datetime.now()).strftime("%Y-%m-%d-%H-%M")
    folder_name = f"{ts}_{sanitize_backbone_name(backbone)}"
    run_dir = Path(models_dir) / folder_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_weights_filename(weights_format: str = "safetensors") -> str:
    """Return standardized weights filename `weights.<ext>` for a supported format."""
    ext = weights_format.strip().lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    if ext not in SUPPORTED_BINARY_EXTENSIONS:
        raise ValueError(
            f"Unsupported weights format '{weights_format}'. Supported: {SUPPORTED_BINARY_EXTENSIONS}"
        )
    return f"weights{ext}"


def save_binary(
    model: PreTrainedModel,
    path: str | Path,
    backbone: str = "bert-base-cased",
    threshold: float = 0.5,
    max_length: int = 512,
    extra_metadata: dict[str, Any] | None = None,
    include_architecture_config: bool = False,
) -> Path:
    """Export a fine-tuned TokenClassification model into a SINGLE binary file (.safetensors, .pt, or .bin)."""
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ext = target_path.suffix.lower()

    if ext not in SUPPORTED_BINARY_EXTENSIONS:
        raise ValueError(
            f"Unsupported binary extension '{ext}'. Supported extensions: {SUPPORTED_BINARY_EXTENSIONS}"
        )

    num_labels = getattr(model.config, "num_labels", 2)
    metadata: dict[str, str] = {
        "backbone": str(backbone),
        "num_labels": str(num_labels),
        "threshold": str(threshold),
        "max_length": str(max_length),
    }
    if include_architecture_config and hasattr(model, "config"):
        metadata["config_json"] = json.dumps(model.config.to_dict())

    if extra_metadata:
        for k, v in extra_metadata.items():
            metadata[str(k)] = str(v)

    cpu_state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    if ext == ".safetensors":
        save_file(cpu_state_dict, str(target_path), metadata=metadata)
    else:
        payload = {
            "metadata": metadata,
            "state_dict": cpu_state_dict,
        }
        torch.save(payload, target_path)

    size_mb = target_path.stat().st_size / (1024 * 1024)
    logger.info(
        "Saved single binary model to '%s' (%.2f MB | backbone=%s | threshold=%.2f | max_length=%d)",
        target_path,
        size_mb,
        backbone,
        threshold,
        max_length,
    )
    return target_path


def _resolve_binary_file(path: str | Path) -> Path:
    """Accept either a direct binary file path or a model run directory containing `weights.<ext>`."""
    candidate = Path(path)
    if not candidate.exists():
        raise FileNotFoundError(f"Model path not found: {candidate}")

    if candidate.is_dir():
        for ext in SUPPORTED_BINARY_EXTENSIONS:
            std_file = candidate / f"weights{ext}"
            if std_file.is_file():
                return std_file
        return find_latest_binary(candidate)

    return candidate


def load_binary(
    path: str | Path,
    backbone: str | None = None,
    device: str | torch.device = "cpu",
) -> tuple[PreTrainedModel, dict[str, Any]]:
    """Load a fine-tuned TokenClassification model from a binary file OR a model run folder."""
    binary_path = _resolve_binary_file(path)

    ext = binary_path.suffix.lower()
    if ext not in SUPPORTED_BINARY_EXTENSIONS:
        raise ValueError(
            f"Unsupported binary extension '{ext}'. Supported extensions: {SUPPORTED_BINARY_EXTENSIONS}"
        )

    state_dict: dict[str, torch.Tensor] = {}
    metadata: dict[str, Any] = {}

    if ext == ".safetensors":
        with safe_open(str(binary_path), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
            metadata.update(raw_meta)
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
    else:
        payload = torch.load(binary_path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            metadata.update(payload.get("metadata", {}))
            state_dict = payload["state_dict"]
        elif isinstance(payload, dict):
            state_dict = payload
        else:
            raise ValueError(f"Invalid binary checkpoint structure in {binary_path}")

    resolved_backbone = backbone or metadata.get("backbone", "bert-base-cased")
    num_labels = int(metadata.get("num_labels", 2))
    metadata["backbone"] = resolved_backbone
    metadata["num_labels"] = num_labels
    metadata["threshold"] = float(metadata.get("threshold", 0.5))
    metadata["max_length"] = int(metadata.get("max_length", 512))

    if "config_json" in metadata:
        config_dict = json.loads(metadata["config_json"])
        model_type = config_dict.pop("model_type", "bert")
        config = AutoConfig.for_model(model_type, **config_dict)
    else:
        config = load_pretrained_cache_first(
            AutoConfig,
            resolved_backbone,
            num_labels=num_labels,
            id2label={0: "O", 1: "B-SENT"},
            label2id={"O": 0, "B-SENT": 1},
        )

    model = AutoModelForTokenClassification.from_config(config)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, metadata


def find_latest_binary(directory: str | Path | None = None) -> Path:
    """Find the most recent binary checkpoint (.safetensors, .pt, .bin) inside `directory` or its run subfolders.

    If `directory` is omitted, searches `get_default_models_dir()` (`~/.nssp/models`, overridable via `NSSP_HOME`).
    """
    dir_path = Path(directory) if directory is not None else get_default_models_dir()
    if not dir_path.exists():
        raise FileNotFoundError(f"Models directory does not exist: {dir_path}")

    candidates = [
        p
        for p in dir_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_BINARY_EXTENSIONS
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No binary checkpoints ({', '.join(SUPPORTED_BINARY_EXTENSIONS)}) found in '{dir_path}'."
        )

    # Sort by modification time, breaking ties chronologically by parent folder + filename
    candidates.sort(key=lambda p: (p.stat().st_mtime, str(p)))
    return candidates[-1]
