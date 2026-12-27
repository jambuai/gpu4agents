"""Where gpu.yaml's numbers come from: fetch two public HF documents,
derive a VRAM/parser suggestion, cite the sources. Mocked against the real
shapes HuggingFace returns (see the live JSON captured while building this).
"""

from __future__ import annotations

import httpx
import pytest
import respx

from gpu4agents.core import model_inspect
from gpu4agents.core.errors import JambuError
from gpu4agents.core.model_inspect import (
    HF_API_BASE,
    HF_HUB_BASE,
    ModelInspection,
    ModelInspectError,
    _bytes_per_param_for,
    fetch_hf_api_metadata,
    fetch_hf_config,
    inspect_model,
)

QWEN25_API = {
    "id": "Qwen/Qwen2.5-7B-Instruct",
    "gated": False,
    "safetensors": {"parameters": {"BF16": 7615616512}, "total": 7615616512},
}
QWEN25_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "torch_dtype": "bfloat16",
    "max_position_embeddings": 32768,
}

QWYTHOS_API = {
    "id": "empero-ai/Qwythos-9B-v2",
    "gated": False,
    "safetensors": {"parameters": {"BF16": 9653104368}, "total": 9653104368},
}
QWYTHOS_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
}

FP8_API = {
    "id": "orcarouter/Qwen3.8-27B-Uncensored-FP8",
    "gated": "auto",
    "safetensors": {
        "parameters": {"BF16": 3082220272, "F8_E4M3": 24699207680},
        "total": 27781427952,
    },
}


@respx.mock
def test_config_fetch_retries_a_429_then_succeeds(monkeypatch):
    monkeypatch.setattr(model_inspect, "_HF_ATTEMPTS", 2)
    monkeypatch.setattr(model_inspect, "_HF_BACKOFF", 0.0)
    url = f"{HF_HUB_BASE}/org/m/raw/main/config.json"
    route = respx.get(url).mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json={"torch_dtype": "bfloat16"})]
    )
    assert fetch_hf_config("org/m")["torch_dtype"] == "bfloat16"
    assert route.call_count == 2


@respx.mock
def test_config_fetch_falls_back_to_cache_when_rate_limited(monkeypatch):
    monkeypatch.setattr(model_inspect, "_HF_ATTEMPTS", 2)
    monkeypatch.setattr(model_inspect, "_HF_BACKOFF", 0.0)
    url = f"{HF_HUB_BASE}/org/m/raw/main/config.json"
    respx.get(url).mock(
        side_effect=[
            httpx.Response(200, json={"torch_dtype": "float16"}),
            httpx.Response(429),
            httpx.Response(429),
        ]
    )
    assert fetch_hf_config("org/m")["torch_dtype"] == "float16"  # 200 populates the cache
    assert fetch_hf_config("org/m")["torch_dtype"] == "float16"  # 429 x2, served from cache


@respx.mock
def test_config_fetch_raises_a_clear_rate_limit_error_without_cache(monkeypatch):
    monkeypatch.setattr(model_inspect, "_HF_ATTEMPTS", 2)
    monkeypatch.setattr(model_inspect, "_HF_BACKOFF", 0.0)
    url = f"{HF_HUB_BASE}/org/m/raw/main/config.json"
    respx.get(url).mock(return_value=httpx.Response(429))
    with pytest.raises(ModelInspectError) as exc:
        fetch_hf_config("org/m")
    assert "429" in str(exc.value) or "rate" in str(exc.value).lower()


def _mock(repo, api_json, config_json=None, config_status=200):
    respx.get(f"{HF_API_BASE}/{repo}").mock(return_value=httpx.Response(200, json=api_json))
    url = f"{HF_HUB_BASE}/{repo}/raw/main/config.json"
    if config_status == 200:
        respx.get(url).mock(return_value=httpx.Response(200, json=config_json or {}))
    else:
        respx.get(url).mock(return_value=httpx.Response(config_status))


@respx.mock
def test_plain_bf16_model_gets_a_full_reading():
    _mock("Qwen/Qwen2.5-7B-Instruct", QWEN25_API, QWEN25_CONFIG)
    result = inspect_model("Qwen/Qwen2.5-7B-Instruct")

    assert result.total_params == 7615616512
    assert result.param_dtype == "BF16"
    assert result.bytes_per_param == 2.0
    assert result.weight_gb == pytest.approx(15.23, abs=0.01)
    assert result.suggested_min_vram_gb == 22  # ceil(15.23*1.3 + 2)
    assert result.suggested_tool_call_parser == "hermes"
    assert result.is_hybrid_attention is False
    assert result.needs_trust_remote_code is False
    assert result.gated is False
    assert result.notes == []


@respx.mock
def test_hybrid_architecture_is_flagged_and_parser_left_unguessed():
    _mock("empero-ai/Qwythos-9B-v2", QWYTHOS_API, QWYTHOS_CONFIG)
    result = inspect_model("empero-ai/Qwythos-9B-v2")

    assert result.is_hybrid_attention is True
    assert result.suggested_tool_call_parser is None
    assert any("Ampere" in note for note in result.notes)
    assert any("could not guess" in note for note in result.notes)
    snippet = result.to_yaml_snippet()
    assert "name_filter: A6000" in snippet


@respx.mock
def test_dominant_dtype_wins_for_mixed_precision_checkpoints():
    """FP8 checkpoints keep a few tensors (norms/embeddings) in bf16 - the
    estimate should use the dtype that's actually most of the weight, not
    whichever key happens to sort first.
    """
    _mock(
        "orcarouter/Qwen3.8-27B-Uncensored-FP8",
        FP8_API,
        {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"},
    )
    result = inspect_model("orcarouter/Qwen3.8-27B-Uncensored-FP8")

    assert result.param_dtype == "F8_E4M3"
    assert result.bytes_per_param == 1.0
    assert result.total_params == 27781427952
    assert result.gated == "auto" or result.gated is True or result.gated  # truthy either way


@respx.mock
def test_quantization_config_overrides_dtype_for_byte_width():
    _mock(
        "org/some-awq-model",
        {"id": "org/some-awq-model", "gated": False, "safetensors": {"total": 7_000_000_000}},
        {
            "architectures": ["LlamaForCausalLM"],
            "torch_dtype": "float16",
            "quantization_config": {"quant_method": "awq"},
        },
    )
    result = inspect_model("org/some-awq-model")
    assert result.quant_method == "awq"
    assert result.bytes_per_param == 0.5  # awq wins over the float16 torch_dtype


@respx.mock
def test_auto_map_means_trust_remote_code():
    _mock(
        "org/custom-code-model",
        {"id": "org/custom-code-model", "gated": False, "safetensors": {"total": 1_000_000_000}},
        {"architectures": ["CustomForCausalLM"], "auto_map": {"AutoModel": "modeling.CustomModel"}},
    )
    result = inspect_model("org/custom-code-model")
    assert result.needs_trust_remote_code is True
    assert "trust_remote_code: true" in result.to_yaml_snippet()


@respx.mock
def test_missing_safetensors_metadata_is_reported_not_guessed():
    _mock(
        "org/gguf-only-repo",
        {"id": "org/gguf-only-repo", "gated": False},
        {"architectures": ["SomeForCausalLM"]},
    )
    result = inspect_model("org/gguf-only-repo")
    assert result.total_params is None
    assert result.suggested_min_vram_gb is None
    assert any("no safetensors metadata" in note for note in result.notes)
    assert "UNKNOWN" in result.to_yaml_snippet()


@respx.mock
def test_config_json_absent_is_not_fatal():
    """Some repos (pure GGUF, for instance) have no config.json at the repo
    root - degrade gracefully instead of failing the whole inspection.
    """
    respx.get(f"{HF_API_BASE}/org/gguf-repo").mock(
        return_value=httpx.Response(
            200, json={"id": "org/gguf-repo", "gated": False, "safetensors": {"total": 1}}
        )
    )
    respx.get(f"{HF_HUB_BASE}/org/gguf-repo/raw/main/config.json").mock(
        return_value=httpx.Response(404)
    )
    result = inspect_model("org/gguf-repo")
    assert result.architectures == []
    assert result.model_type is None


@respx.mock
def test_unknown_repo_is_a_normalized_error():
    respx.get(f"{HF_API_BASE}/org/does-not-exist").mock(return_value=httpx.Response(404))
    with pytest.raises(JambuError):
        inspect_model("org/does-not-exist")


@respx.mock
def test_gated_repo_without_a_token_is_a_clear_error():
    respx.get(f"{HF_API_BASE}/org/gated-repo").mock(
        return_value=httpx.Response(200, json={"id": "org/gated-repo", "gated": "manual"})
    )
    respx.get(f"{HF_HUB_BASE}/org/gated-repo/raw/main/config.json").mock(
        return_value=httpx.Response(403)
    )
    with pytest.raises(JambuError) as exc:
        inspect_model("org/gated-repo")
    assert "gated" in str(exc.value).lower()


@respx.mock
def test_a_token_is_sent_when_provided():
    route = respx.get(f"{HF_API_BASE}/org/gated-repo").mock(
        return_value=httpx.Response(200, json={"id": "org/gated-repo", "gated": "manual"})
    )
    respx.get(f"{HF_HUB_BASE}/org/gated-repo/raw/main/config.json").mock(
        return_value=httpx.Response(200, json={})
    )
    inspect_model("org/gated-repo", token="hf_xxx")
    assert route.calls[0].request.headers["authorization"] == "Bearer hf_xxx"


@respx.mock
def test_a_hybrid_model_too_big_for_a6000_does_not_suggest_it():
    """Regression: name_filter: A6000 was suggested even for a 70GB-weight
    MoE model that could never fit a 48GB card.
    """
    _mock(
        "empero-ai/Qwen3.8-35B-A3B-Distill",
        {
            "id": "empero-ai/Qwen3.8-35B-A3B-Distill",
            "gated": False,
            "safetensors": {"parameters": {"BF16": 35_110_000_000}, "total": 35_110_000_000},
        },
        {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe"},
    )
    result = inspect_model("empero-ai/Qwen3.8-35B-A3B-Distill")
    assert result.suggested_min_vram_gb > 44
    snippet = result.to_yaml_snippet()
    assert "name_filter: A6000" not in snippet
    assert "count: 2" in snippet  # suggested as a commented-out option


def _inspection_with_config(config, total_params=None, dtype=None):
    return ModelInspection(
        repo_id="x/y", revision="main", hf_config=config,
        total_params=total_params, param_dtype=dtype,
        bytes_per_param=_bytes_per_param_for(dtype, None),
    )


def test_dims_parsed_from_config_with_gqa():
    insp = _inspection_with_config({
        "num_hidden_layers": 28, "num_attention_heads": 28,
        "num_key_value_heads": 4, "hidden_size": 3584,
    })
    assert insp.n_hidden_layers == 28
    assert insp.n_kv_heads == 4
    assert insp.head_dim == 128  # hidden_size / num_attention_heads


def test_kv_heads_fall_back_to_attention_heads_when_absent():
    insp = _inspection_with_config({
        "num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096,
    })
    assert insp.n_kv_heads == 32  # MHA fallback, no num_key_value_heads


def test_dense_model_has_every_param_active():
    insp = _inspection_with_config(
        {"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096},
        total_params=7_000_000_000,
    )
    assert insp.is_moe is False
    assert insp.active_params == 7_000_000_000


def test_moe_active_params_are_a_fraction_of_the_total():
    # Qwen3-style: num_experts / num_experts_per_tok in the config. Only a
    # fraction of the weights move per token, so active < total, and the
    # estimate is conservative (well above total * k/E) rather than optimistic.
    insp = _inspection_with_config(
        {"num_hidden_layers": 48, "num_attention_heads": 32, "hidden_size": 4096,
         "num_experts": 128, "num_experts_per_tok": 8},
        total_params=30_000_000_000,
    )
    assert insp.is_moe is True
    frac = insp.active_params / 30_000_000_000
    assert 8 / 128 < frac < 0.5  # above the bare expert ratio, well below total


def test_moe_reads_mixtral_and_deepseek_key_names():
    mixtral = _inspection_with_config(
        {"num_local_experts": 8, "num_experts_per_tok": 2}, total_params=47_000_000_000,
    )
    deepseek = _inspection_with_config(
        {"n_routed_experts": 256, "num_experts_per_tok": 8}, total_params=671_000_000_000,
    )
    assert mixtral.is_moe is True and mixtral.active_params < 47_000_000_000
    assert deepseek.is_moe is True and deepseek.active_params < 671_000_000_000


def test_active_params_is_none_without_a_total():
    insp = _inspection_with_config(
        {"num_experts": 128, "num_experts_per_tok": 8}, total_params=None,
    )
    assert insp.active_params is None


def _hybrid_inspection(config, total_params=None, dtype="float16"):
    from gpu4agents.core.model_inspect import ModelInspection, _bytes_per_param_for
    return ModelInspection(
        repo_id="x/hybrid", revision="main", hf_config=config, model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"], is_hybrid_attention=True,
        total_params=total_params, param_dtype=dtype,
        bytes_per_param=_bytes_per_param_for(dtype, None),
    )


def test_hybrid_kv_counts_only_full_attention_layers_from_layer_types():
    # Qwen3.5: 64 layers, full_attention every 4th -> 16 KV-bearing layers.
    layer_types = ["linear_attention", "linear_attention", "linear_attention",
                   "full_attention"] * 16
    insp = _hybrid_inspection({
        "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
        "head_dim": 256, "full_attention_interval": 4, "layer_types": layer_types,
    })
    assert insp.n_full_attn_layers == 16
    assert insp.kv_layers == 16  # not 64


def test_hybrid_falls_back_to_full_attention_interval():
    insp = _hybrid_inspection({
        "num_hidden_layers": 48, "num_attention_heads": 24, "num_key_value_heads": 4,
        "head_dim": 128, "full_attention_interval": 4,
    })
    assert insp.n_full_attn_layers == 12  # 48 / 4
    assert insp.kv_layers == 12


def test_hybrid_with_no_pattern_stays_conservative():
    # A hybrid we can't read the pattern for keeps every layer (overestimate),
    # rather than guessing a fraction that could under-rent.
    insp = _hybrid_inspection({
        "num_hidden_layers": 32, "num_attention_heads": 24, "num_key_value_heads": 4,
        "head_dim": 128,
    })
    assert insp.n_full_attn_layers is None
    assert insp.kv_layers == 32


def test_dense_model_kv_layers_is_every_layer():
    insp = _inspection_with_config(
        {"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096})
    assert insp.n_full_attn_layers is None
    assert insp.kv_layers == 32


def test_supports_mtp_from_config():
    # A model that ships MTP (multi-token-prediction) weights declares the layer
    # count in its config; that gates offering MTP speculative decoding.
    with_mtp = _inspection_with_config({"num_hidden_layers": 64, "mtp_num_hidden_layers": 1})
    without = _inspection_with_config({"num_hidden_layers": 64})
    assert with_mtp.supports_mtp is True
    assert without.supports_mtp is False


def test_sliding_window_model_keeps_every_layer():
    # Gemma3-style: layer_types alternate sliding_attention / full_attention, but
    # it is NOT a Mamba hybrid and the sliding layers DO hold a KV cache. The
    # reduction must not apply (dropping them would under-size and OOM on rent).
    from gpu4agents.core.model_inspect import ModelInspection, _bytes_per_param_for
    layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 10  # 60 layers
    insp = ModelInspection(
        repo_id="google/gemma-3", revision="main", model_type="gemma3",
        architectures=["Gemma3ForConditionalGeneration"], is_hybrid_attention=False,
        total_params=27_000_000_000, param_dtype="bfloat16",
        bytes_per_param=_bytes_per_param_for("bfloat16", None),
        hf_config={"num_hidden_layers": 60, "num_attention_heads": 32,
                   "num_key_value_heads": 8, "head_dim": 128, "layer_types": layer_types},
    )
    assert insp.n_full_attn_layers is None  # no reduction for a non-hybrid
    assert insp.kv_layers == 60


def test_hybrid_agentic_vram_is_a_fraction_of_the_all_layers_number():
    layer_types = ["linear_attention", "linear_attention", "linear_attention",
                   "full_attention"] * 16
    hybrid = _hybrid_inspection({
        "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
        "head_dim": 256, "layer_types": layer_types,
    }, total_params=27_000_000_000)
    # Same dims but sized as if every layer bore KV (the old behaviour).
    all_layers = hybrid.agentic_min_vram_gb(204800, 1)
    assert all_layers is not None
    # A dense twin (no hybrid flag, no layer_types) at 64 layers for comparison.
    dense = _inspection_with_config(
        {"num_hidden_layers": 64, "num_attention_heads": 24,
         "num_key_value_heads": 4, "head_dim": 256}, total_params=27_000_000_000,
        dtype="float16")
    # Counting 16 KV layers instead of 64 saves ~3/4 of the KV cache (~40 GB at
    # this context), which is what turns a false "no fit" into a fit.
    assert dense.agentic_min_vram_gb(204800, 1) - all_layers > 35


def test_active_fraction_applies_to_any_total():
    # The MoE fraction is exposed so a caller can apply it to a param count
    # that came from --params-billions, not only the inspected total.
    dense = _inspection_with_config({"num_hidden_layers": 32}, total_params=7_000_000_000)
    assert dense.active_fraction == 1.0
    moe = _inspection_with_config(
        {"num_experts": 128, "num_experts_per_tok": 8}, total_params=30_000_000_000)
    assert 8 / 128 < moe.active_fraction < 0.5
    # active_params is just the fraction times the inspected total.
    assert moe.active_params == round(30_000_000_000 * moe.active_fraction)


def test_agentic_min_vram_exceeds_flat_floor_for_long_context():
    insp = _inspection_with_config(
        {"num_hidden_layers": 28, "num_attention_heads": 28,
         "num_key_value_heads": 4, "hidden_size": 3584},
        total_params=7_600_000_000, dtype="bf16")
    assert insp.agentic_min_vram_gb(131072, 8) > (insp.suggested_min_vram_gb or 0)


def test_agentic_min_vram_none_when_dims_missing():
    insp = _inspection_with_config({}, total_params=7_600_000_000, dtype="bf16")
    assert insp.agentic_min_vram_gb(8192, 1) is None
    assert "n_kv_heads" in insp.to_dict()


@respx.mock
def test_a_401_with_a_token_blames_the_token_not_gating():
    # A bad or expired token 401s even on a public repo; the error must say the
    # token is the problem, not that the model is gated (the root cause of a
    # confusing "gpu setup exited 2" when a stale smoke-test token was saved).
    respx.get(f"{HF_API_BASE}/org/public-model").mock(return_value=httpx.Response(401))
    with pytest.raises(ModelInspectError) as exc:
        fetch_hf_api_metadata("org/public-model", token="hf_bogus")
    msg = str(exc.value).lower()
    assert "token" in msg and "invalid" in msg
    assert "gated or private" not in msg


@respx.mock
def test_a_401_without_a_token_says_gated():
    respx.get(f"{HF_API_BASE}/org/gated-model").mock(return_value=httpx.Response(401))
    with pytest.raises(ModelInspectError) as exc:
        fetch_hf_api_metadata("org/gated-model")
    assert "gated or private" in str(exc.value).lower()


@respx.mock
def test_config_fetch_401_with_a_token_blames_the_token():
    url = f"{HF_HUB_BASE}/org/public-model/raw/main/config.json"
    respx.get(url).mock(return_value=httpx.Response(401))
    with pytest.raises(ModelInspectError) as exc:
        fetch_hf_config("org/public-model", token="hf_bogus")
    msg = str(exc.value).lower()
    assert "token" in msg and "gated or private" not in msg


def test_mxfp4_is_sized_from_its_quant_method():
    # openai/gpt-oss-120b: quantization_config.quant_method == "mxfp4", packed weights stored as U8.
    assert _bytes_per_param_for("U8", "mxfp4") == 0.55
    assert 60 < 117e9 * _bytes_per_param_for("U8", "mxfp4") / 1e9 < 70
