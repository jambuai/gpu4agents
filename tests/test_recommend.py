from types import SimpleNamespace

from gpu4agents.cli.recommend import build_recommendation


KEYS = {"model", "engine", "quant", "context", "agents", "weights_gb", "kv_cache_gb",
        "vram_needed_gb", "fits", "offer", "reason", "suggestions"}
OFFER_KEYS = {"id", "gpu", "vram_gb", "hourly_cost_usd", "region"}


def fake_offer(vram, price, id=None, gpu="GPU", region="us"):
    return {"id": id or f"o{vram}", "gpu": gpu, "count": 1, "vram_gb": vram,
            "disk_gb": 100, "hourly_cost_usd": price, "region": region}


def fake_inspection(min_vram_needed, weight_gb=15.0):
    # 32 layers, 8 kv heads, head_dim 128 -> 131072 bytes/token of KV.
    return SimpleNamespace(
        repo_id="org/m", hf_api={}, weight_gb=weight_gb, total_params=int(weight_gb * 1e9 / 2),
        bytes_per_param=2.0, n_hidden_layers=32, n_kv_heads=8, head_dim=128,
        agentic_min_vram_gb=lambda ctx, seqs, weight_gb_override=None: min_vram_needed,
    )


def run_recommend(model, context, agents, offers, min_vram_needed, budget=None, quant=None):
    insp = fake_inspection(min_vram_needed)
    return build_recommendation(insp, model=model, context=context, agents=agents,
                                quant=quant, offers=offers, budget=budget)


def test_recommend_returns_cheapest_fitting_offer():
    out = run_recommend(model="org/m", context=32768, agents=1,
                        offers=[fake_offer(vram=24, price=0.3),
                                fake_offer(vram=80, price=1.2)],
                        min_vram_needed=20)
    assert out["fits"] is True
    assert out["offer"]["vram_gb"] == 24 and out["offer"]["hourly_cost_usd"] == 0.3


def test_recommend_no_fit_lists_suggestions():
    out = run_recommend(model="org/m", context=1048576, agents=8,
                        offers=[fake_offer(vram=80, price=1.2)],
                        min_vram_needed=300, budget=1.5)
    assert out["fits"] is False and out["offer"] is None
    assert any("contexto" in s for s in out["suggestions"])
    assert any("teto" in s for s in out["suggestions"])
    assert "300" in out["reason"]


def test_recommend_json_has_sizing_breakdown():
    out = run_recommend(model="org/m", context=32768, agents=1,
                        offers=[fake_offer(80, 1.2)], min_vram_needed=50)
    assert set(out) == KEYS
    assert isinstance(out["suggestions"], list)
    assert set(out["offer"]) == OFFER_KEYS
    assert out["engine"] == "vllm" and out["vram_needed_gb"] == 50
    assert out["kv_cache_gb"] == round(131072 * 32768 / 1e9, 2)


def test_budget_excludes_pricey_fit_and_suggests_raising_cap():
    out = run_recommend(model="org/m", context=32768, agents=1,
                        offers=[fake_offer(80, 1.2)], min_vram_needed=50, budget=1.0)
    assert out["fits"] is False
    assert any("teto" in s and "1.2" in s for s in out["suggestions"])


def test_gguf_quant_infers_llama_and_uses_quant_weight():
    seen = {}
    insp = fake_inspection(30)
    insp.agentic_min_vram_gb = lambda c, s, weight_gb_override=None: seen.setdefault("w", weight_gb_override) or 30
    out = build_recommendation(insp, model="org/m-GGUF", context=8192, agents=2,
                               quant="Q4_K_M", offers=[fake_offer(80, 1.0)], budget=None)
    assert out["engine"] == "llama" and out["quant"] == "Q4_K_M"
    assert seen["w"] is not None and seen["w"] < 15.0  # smaller than the bf16 weights


def real_dims_inspection(total_params, hf_api=None, bpp=None):
    from gpu4agents.core.model_inspect import ModelInspection
    return ModelInspection(
        repo_id="org/m-GGUF", revision="main", total_params=total_params,
        bytes_per_param=bpp, hf_api=hf_api or {},
        hf_config={"num_hidden_layers": 32, "num_key_value_heads": 8,
                   "num_attention_heads": 32, "hidden_size": 4096},
    )


def test_dtype_quant_keeps_vllm_engine():
    out = build_recommendation(real_dims_inspection(8_000_000_000, bpp=2.0), model="org/m",
                               context=8192, agents=1, quant="awq",
                               offers=[fake_offer(80, 1.0)], budget=None)
    assert out["engine"] == "vllm" and out["weights_gb"] == 4.0


def test_gguf_without_safetensors_needs_params_billions():
    import pytest
    from gpu4agents.core.errors import ConfigError
    insp = real_dims_inspection(None)
    with pytest.raises(ConfigError, match="--params-billions"):
        build_recommendation(insp, model="org/m-GGUF", context=8192, agents=1,
                             quant="Q4_K_M", offers=[], budget=None)
    out = build_recommendation(insp, model="org/m-GGUF", context=8192, agents=1,
                               quant="Q4_K_M", offers=[fake_offer(80, 1.0)], budget=None,
                               params_billions=8.0)
    assert out["fits"] and out["engine"] == "llama" and out["weights_gb"] == 4.8


def test_gguf_total_from_hf_api_is_a_fallback():
    insp = real_dims_inspection(None, hf_api={"gguf": {"total": 8_000_000_000}})
    out = build_recommendation(insp, model="org/m-GGUF", context=8192, agents=1,
                               quant="Q4_K_M", offers=[fake_offer(80, 1.0)], budget=None)
    assert out["weights_gb"] == 4.8


def test_invalid_engine_is_rejected():
    import pytest
    from gpu4agents.core.errors import ConfigError
    with pytest.raises(ConfigError):
        build_recommendation(fake_inspection(20), model="org/m", context=8192, agents=1,
                             quant=None, offers=[], budget=None, engine="ollama")


# -- command level (CliRunner, no network) -------------------------------------

def _invoke(monkeypatch, tmp_path, args, insp, offers):
    import json
    from typer.testing import CliRunner
    from gpu4agents.cli import _common, recommend
    from gpu4agents.cli.main import app

    cfg = SimpleNamespace(
        compute=SimpleNamespace(gpu=SimpleNamespace(min_vram_gb=24)),
        budget=SimpleNamespace(max_hourly_cost_usd=2.0),
    )
    eng = SimpleNamespace(config=cfg, offers=lambda limit=10: offers)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(recommend, "inspect_model", lambda *a, **k: insp)
    monkeypatch.setattr(_common.Context, "engine", lambda self: eng)
    result = CliRunner().invoke(app, ["recommend", "--json", *args])
    return result


def test_command_json_contract(monkeypatch, tmp_path):
    import json
    r = _invoke(monkeypatch, tmp_path, ["--model", "org/m", "--context", "32768"],
                real_dims_inspection(8_000_000_000, bpp=2.0), [fake_offer(80, 1.2)])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert set(out) == KEYS and set(out["offer"]) == OFFER_KEYS
    assert out["fits"] is True and isinstance(out["suggestions"], list)
    assert isinstance(out["weights_gb"], float) and isinstance(out["vram_needed_gb"], int)
    assert out["engine"] == "vllm" and out["quant"] is None


def test_command_no_fit_exits_zero(monkeypatch, tmp_path):
    import json
    r = _invoke(monkeypatch, tmp_path, ["--model", "org/m", "--agents", "64"],
                real_dims_inspection(8_000_000_000, bpp=2.0), [fake_offer(24, 0.3)])
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert out["fits"] is False and out["offer"] is None and out["suggestions"]


def test_command_config_error_exits_2(monkeypatch, tmp_path):
    r = _invoke(monkeypatch, tmp_path, ["--model", "org/m-GGUF", "--quant", "Q4_K_M"],
                real_dims_inspection(None), [])
    assert r.exit_code == 2
    r = _invoke(monkeypatch, tmp_path, ["--model", "org/m", "--engine", "ollama"],
                real_dims_inspection(8_000_000_000, bpp=2.0), [])
    assert r.exit_code == 2


def test_command_gguf_with_params_billions(monkeypatch, tmp_path):
    import json
    r = _invoke(monkeypatch, tmp_path,
                ["--model", "org/m-GGUF", "--quant", "Q4_K_M", "--params-billions", "8"],
                real_dims_inspection(None), [fake_offer(80, 1.0)])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["engine"] == "llama"
