from __future__ import annotations

import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def package_version(package_name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(package_name)
    except Exception:
        return None


def runtime_environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "tokenizers": package_version("tokenizers"),
            "transformers": package_version("transformers"),
            "datasets": package_version("datasets"),
            "torch": package_version("torch"),
            "konlpy": package_version("konlpy"),
            "python-mecab-ko": package_version("python-mecab-ko"),
        },
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
    }
    try:
        import torch

        env["torch_cuda"] = {
            "available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "device_count": torch.cuda.device_count(),
            "devices": [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "capability": torch.cuda.get_device_capability(i),
                }
                for i in range(torch.cuda.device_count())
            ],
        }
    except Exception as exc:
        env["torch_cuda_error"] = repr(exc)
    return env


def mecab_environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python-mecab-ko_version": package_version("python-mecab-ko"),
        "konlpy_version": package_version("konlpy"),
        "backend": None,
        "dictionary": None,
        "error": None,
    }
    try:
        from mecab import MeCab

        tagger = MeCab()
        info["backend"] = "python-mecab-ko"
        dictionary_info = getattr(tagger, "dictionary_info", None)
        if callable(dictionary_info):
            info["dictionary"] = str(dictionary_info())
        else:
            info["dictionary"] = str(dictionary_info) if dictionary_info is not None else None
        return info
    except Exception as exc:
        info["python-mecab-ko_error"] = repr(exc)

    try:
        from konlpy.tag import Mecab

        tagger = Mecab()
        info["backend"] = "konlpy.Mecab"
        dictionary = getattr(tagger, "dicpath", None)
        info["dictionary"] = str(dictionary) if dictionary is not None else None
        return info
    except Exception as exc:
        info["error"] = repr(exc)
        return info


def model_parameter_counts(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embedding = 0
    embeddings = getattr(model, "get_input_embeddings", lambda: None)()
    if embeddings is not None:
        embedding = sum(p.numel() for p in embeddings.parameters())
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "embedding_params": int(embedding),
        "non_embedding_params": int(total - embedding),
    }


def write_run_metadata(output_dir: str | Path, filename: str = "run_metadata.json", **metadata) -> None:
    from kotopa.io import save_json

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / filename, metadata)
