# SPDX-License-Identifier: Apache-2.0

import datetime
import hashlib
import json
import os
import platform
import sys
from typing import Any, Dict, Optional, Set

from vllm.version import __version__ as VLLM_VERSION

# Keys that often contain secrets and should be redacted
# Keys that often contain secrets and should be redacted
# matches if the key has these substrings
REDACT_SUBSTRINGS = {
    "secret", "password", "passwd", "authorization", "api_key", "hash", "credential"
}
# natural words that shouldn't trigger redaction even if they contain substrings (e.g. 'hashing')
ALLOWLIST = {
    "max_tokens", "token_id", "tokenizer", "max_position_embeddings", "checksum", "hash_algo"
}

def _sanitize_value(key: str, value: Any) -> Any:
    """Redact value if key suggests it's a secret."""
    if isinstance(value, str):
        key_lower = key.lower()
        if key_lower in ALLOWLIST:
            return value

        # Check for specific sensitive keys or substrings
        if (
            "token" in key_lower and "hf" in key_lower
        ) or (
            any(s in key_lower for s in REDACT_SUBSTRINGS)
        ):
            return "REDACTED"
            
        # Specific exact matches just in case
        if key_lower in {"key", "token", "auth"}:
             return "REDACTED"

        # Basic URL redaction
        if "://" in value and "@" in value:
             parts = value.split("@")
             if "://" in parts[0]:
                 scheme_part = parts[0].split("://")[0]
                 return f"{scheme_part}://REDACTED@{parts[-1]}"
    return value

def _sanitize_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively sanitize a dictionary."""
    sanitized = {}
    for k, v in d.items():
        if isinstance(v, dict):
            sanitized[k] = _sanitize_dict(v)
        elif isinstance(v, list):
             sanitized[k] = [_sanitize_value(k, i) for i in v]
        else:
            sanitized[k] = _sanitize_value(k, v)
    return sanitized

def _canonical_json_digest(data: Any) -> str:
    """Compute stability digest of JSON-serializable data."""
    # We use sort_keys=True and strict separators for stability
    json_bytes = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str  # Fallback for non-serializable types
    ).encode("utf-8")
    return hashlib.sha256(json_bytes).hexdigest()

def build_runtime_metadata(
    args: Any,
    vllm_config: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a comprehensive runtime metadata dictionary."""
    
    # 1. Platform & Python Info
    platform_info = {
        "os": platform.system(),
        "arch": platform.machine(),
        "machine": platform.machine(),  # Redundant but requested in spec
        "release": platform.release(),
    }
    
    python_info = {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
    }
    
    # 2. Engine Info
    engine_info = {
        "name": "vllm",
        "version": VLLM_VERSION,
    }
    
    # 3. Arguments (Sanitized)
    if hasattr(args, "__dict__"):
        args_dict = vars(args)
    else:
        args_dict = dict(args)
        
    sanitized_args = _sanitize_dict(args_dict)
    
    config_digest = _canonical_json_digest(sanitized_args)
    
    runtime_info = {
        "schema_version": "0.1",
        "producer": "vllm",
        "producer_version": VLLM_VERSION,
        "git_revision": None, # TODO: Could propagate this from version.py if available
        "python": python_info,
        "platform": platform_info,
        "engine": engine_info,
        "config": {
            "args": sanitized_args,
            "config_digest": config_digest,
        }
    }

    # 4. Runtime / GPU Info (Best Effort)
    try:
        import torch
        runtime_extra = {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
        runtime_info["runtime"] = runtime_extra
        
        if torch.cuda.is_available():
            gpu_summary = []
            gpu_counts = {}
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                gpu_counts[name] = gpu_counts.get(name, 0) + 1
            
            for name, count in gpu_counts.items():
                gpu_summary.append({"name": name, "count": count})
            
            runtime_info["gpus"] = gpu_summary
    except ImportError:
        pass

    # 5. Model Info (Best Effort)
    if vllm_config:
        # Assuming vllm_config has model_config
        model_config = getattr(vllm_config, "model_config", None)
        if model_config:
             model_info = {
                 "identifier": getattr(model_config, "model", "unknown"),
                 "revision": getattr(model_config, "revision", None),
                 "tokenizer": getattr(model_config, "tokenizer", None),
                 "quantization": getattr(model_config, "quantization", None),
                 "dtype": str(getattr(model_config, "dtype", "unknown")),
             }
             runtime_info["model"] = model_info

    return runtime_info

def save_runtime_metadata(path: str, metadata: Dict[str, Any]) -> None:
    """Atomic write of metadata to file."""
    # Ensure directory exists
    directory = os.path.dirname(os.path.abspath(path))
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        
        os.rename(tmp_path, path)
    except OSError as e:
        # Fallback or logging if needed, but raising is fine for now
        raise OSError(f"Failed to write metadata to {path}: {e}")
