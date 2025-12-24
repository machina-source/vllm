import argparse
import json
import os
import tempfile
from unittest.mock import MagicMock

import pytest

from vllm.utils.metadata import (
    build_runtime_metadata,
    save_runtime_metadata,
    _canonical_json_digest,
    _sanitize_value
)

def test_sanitize_value():
    # Secrets
    assert _sanitize_value("api_key", "secret123") == "REDACTED"
    assert _sanitize_value("hf_token", "secret123") == "REDACTED"
    
    # Check logic: "token" in key and "hf" in key -> REDACTED.
    # "api_key" in substrings -> REDACTED.
    
    assert _sanitize_value("my_password", "topsecret") == "REDACTED"

    # Allowed / Non-Secrets
    assert _sanitize_value("max_tokens", "100") == "100"
    assert _sanitize_value("tokenizer_mode", "auto") == "auto"
    assert _sanitize_value("model_hash", "abc") == "REDACTED" # Contains 'hash' -> REDACTED
    
    # URL
    assert _sanitize_value("url", "http://user:pass@example.com") == "http://REDACTED@example.com"

def test_canonical_json_digest():
    d1 = {"a": 1, "b": 2}
    d2 = {"b": 2, "a": 1}
    assert _canonical_json_digest(d1) == _canonical_json_digest(d2)
    
    # Differing values change digest
    assert _canonical_json_digest(d1) != _canonical_json_digest({"a": 1, "b": 3})
    
    # Types matter (though json dumps converts to same sting if simple)
    # But order matters if not sorted. Our function enforces sort.

def test_build_runtime_metadata():
    args = argparse.Namespace(
        model="gpt2",
        api_key="s3cret",
        port=8000,
        other_config={"nested_secret": "hidden"}
    )
    
    # Mock vllm config
    mock_config = MagicMock()
    mock_config.model_config.model = "gpt2"
    mock_config.model_config.revision = "main"
    mock_config.model_config.tokenizer = "gpt2"
    mock_config.model_config.quantization = None
    mock_config.model_config.dtype = "float16"

    metadata = build_runtime_metadata(args, vllm_config=mock_config)
    
    assert metadata["schema_version"] == "0.1"
    assert metadata["producer"] == "vllm"
    assert metadata["engine"]["name"] == "vllm"
    
    # Check config sanitization
    assert metadata["config"]["args"]["api_key"] == "REDACTED"
    assert metadata["config"]["args"]["other_config"]["nested_secret"] == "REDACTED"
    
    assert metadata["config"]["args"]["model"] == "gpt2"
    assert "config_digest" in metadata["config"]
    
    # Check model info
    assert metadata["model"]["identifier"] == "gpt2"
    assert metadata["model"]["dtype"] == "float16"

def test_save_runtime_metadata():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "metadata.json")
        data = {"test": "data"}
        
        save_runtime_metadata(path, data)
        
        assert os.path.exists(path)
        with open(path, "r") as f:
            loaded = json.load(f)
        assert loaded == data
