"""`gpu recommend --write` persists the recommended runtime config into gpu.yaml.

The user asked for the sizing to be applied in one step, but explicitly, not
silently at setup: running `--write` IS the opt-in. MTP (a strict win when the
model ships the weights) is written automatically; FP8 is written only when the
recommendation needed it to clear the throughput floor. All other data in the
file is preserved and a .bak backup is kept.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from gpu4agents.core.config import merge_runtime_overrides
from gpu4agents.core.errors import ConfigError
from gpu4agents.cli.recommend import build_runtime_overrides


# -- the pure overrides builder ---------------------------------------------


def _insp(supports_mtp=False):
    return SimpleNamespace(supports_mtp=supports_mtp, n_full_attn_layers=None, n_hidden_layers=32)


def test_overrides_always_carry_context_length():
    ov = build_runtime_overrides({"recommended_max_num_seqs": None, "speedup_path": None},
                                 _insp(), context_length=8192)
    assert ov["context_length"] == 8192
    assert "vllm_args" not in ov  # nothing to apply for a plain dense model
    assert "max_num_seqs" not in ov


def test_overrides_add_mtp_when_the_model_ships_it():
    ov = build_runtime_overrides({"recommended_max_num_seqs": None, "speedup_path": None},
                                 _insp(supports_mtp=True), context_length=8192)
    assert ov["vllm_args"]["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 2}
    assert "quantization" not in ov["vllm_args"]  # MTP is a win; FP8 is not auto


def test_overrides_add_fp8_only_when_the_recommendation_needed_it():
    result = {
        "recommended_max_num_seqs": 4,
        "speedup_path": {"vllm_args": {"quantization": "fp8"}},
    }
    ov = build_runtime_overrides(result, _insp(supports_mtp=True), context_length=204800)
    assert ov["max_num_seqs"] == 4
    assert ov["vllm_args"]["quantization"] == "fp8"
    assert ov["vllm_args"]["speculative_config"]["method"] == "mtp"


# -- merging into gpu.yaml, preserving everything else ----------------------


def _write(path, text):
    path.write_text(text)
    return path


def test_merge_sets_runtime_keys_and_keeps_other_data(tmp_path):
    cfg = _write(tmp_path / "gpu.yaml", (
        "model:\n  id: org/m\n"
        "runtime:\n  engine: vllm\n  dtype: bfloat16\n"
        "budget:\n  max_hourly_cost_usd: 3\n"
    ))
    merge_runtime_overrides(cfg, {"context_length": 8192, "max_num_seqs": 4,
                                  "vllm_args": {"quantization": "fp8"}})
    raw = yaml.safe_load(cfg.read_text())
    assert raw["runtime"]["context_length"] == 8192
    assert raw["runtime"]["max_num_seqs"] == 4
    assert raw["runtime"]["vllm_args"] == {"quantization": "fp8"}
    assert raw["runtime"]["engine"] == "vllm"  # untouched
    assert raw["runtime"]["dtype"] == "bfloat16"  # untouched
    assert raw["budget"]["max_hourly_cost_usd"] == 3  # untouched
    assert raw["model"]["id"] == "org/m"  # untouched


def test_merge_writes_a_backup(tmp_path):
    cfg = _write(tmp_path / "gpu.yaml", "runtime:\n  engine: vllm\n")
    original = cfg.read_text()
    merge_runtime_overrides(cfg, {"context_length": 4096})
    assert (tmp_path / "gpu.yaml.bak").read_text() == original


def test_merge_targets_the_gpu_runtime_section_in_a_shared_doc(tmp_path):
    # A gpu.yaml shared with other Jambu tools nests our config under gpu_runtime:.
    cfg = _write(tmp_path / "gpu.yaml", (
        "other_tool:\n  setting: keep-me\n"
        "gpu_runtime:\n  runtime:\n    engine: vllm\n"
    ))
    merge_runtime_overrides(cfg, {"context_length": 4096})
    raw = yaml.safe_load(cfg.read_text())
    assert raw["gpu_runtime"]["runtime"]["context_length"] == 4096
    assert raw["other_tool"]["setting"] == "keep-me"  # other tool's data survives


def test_merge_deep_merges_vllm_args(tmp_path):
    cfg = _write(tmp_path / "gpu.yaml", (
        "runtime:\n  engine: vllm\n  vllm_args:\n    enforce_eager: true\n"
    ))
    merge_runtime_overrides(cfg, {"vllm_args": {"quantization": "fp8"}})
    raw = yaml.safe_load(cfg.read_text())
    assert raw["runtime"]["vllm_args"] == {"enforce_eager": True, "quantization": "fp8"}


def test_merge_rejects_a_non_mapping_runtime(tmp_path):
    cfg = _write(tmp_path / "gpu.yaml", "runtime: not-a-mapping\n")
    with pytest.raises(ConfigError):
        merge_runtime_overrides(cfg, {"context_length": 4096})
