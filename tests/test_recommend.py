from types import SimpleNamespace

from gpu4agents.cli.recommend import build_recommendation


KEYS = {"model", "engine", "quant", "context", "agents", "weights_gb", "kv_cache_gb",
        "vram_needed_gb", "fits", "offer", "reason", "suggestions", "nearest_offer",
        "active_params_b", "min_throughput", "est_tok_s", "est_tok_s_basis",
        "kv_layers", "recommended_max_num_seqs", "speedup_path"}
OFFER_KEYS = {"id", "gpu", "vram_gb", "hourly_cost_usd", "region", "est_tok_s"}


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
    assert out["fits"] is False and out["offer"] is None and out["nearest_offer"] is None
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
    assert out["nearest_offer"]["id"] == "o80"
    assert out["nearest_offer"]["hourly_cost_usd"] == 1.2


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


def moe_inspection(total_params, n_experts, n_active, bpp=2.0):
    from gpu4agents.core.model_inspect import ModelInspection
    return ModelInspection(
        repo_id="org/moe", revision="main", total_params=total_params, bytes_per_param=bpp,
        hf_config={"num_hidden_layers": 48, "num_key_value_heads": 8,
                   "num_attention_heads": 32, "hidden_size": 4096,
                   "num_experts": n_experts, "num_experts_per_tok": n_active},
    )


def test_offers_carry_an_estimated_tok_s_for_known_cards():
    # 7B dense fp16 on an RTX 4090 (~1008 GB/s): ~58 tok/s single stream.
    insp = real_dims_inspection(7_000_000_000, bpp=2.0)
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")], budget=None)
    assert out["active_params_b"] == 7.0
    assert out["offer"]["est_tok_s"] == 58
    assert out["est_tok_s"] == 58


def test_unknown_card_has_no_tok_s_estimate():
    insp = real_dims_inspection(7_000_000_000, bpp=2.0)
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[fake_offer(80, 1.0, gpu="Mystery Card")], budget=None)
    assert out["offer"]["est_tok_s"] is None


def test_moe_is_estimated_faster_than_its_total_would_suggest():
    # 30B total, 128 experts, 8 active: throughput tracks ~active, not 30B.
    insp = moe_inspection(30_000_000_000, n_experts=128, n_active=8)
    out = build_recommendation(insp, model="org/moe", context=8192, agents=1, quant=None,
                               offers=[fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")], budget=None)
    dense30 = build_recommendation(
        real_dims_inspection(30_000_000_000, bpp=2.0), model="org/m", context=8192,
        agents=1, quant=None, offers=[fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")], budget=None)
    assert out["active_params_b"] < 30.0
    assert out["offer"]["est_tok_s"] > dense30["offer"]["est_tok_s"] * 2


def test_min_throughput_skips_a_card_that_fits_but_is_too_slow():
    # A 24B fp16 fits in 80 GB on both, but on a 4090 (~17 tok/s) it fails a
    # 40 tok/s floor; the pricier H100 (~56 tok/s) clears it.
    insp = real_dims_inspection(24_000_000_000, bpp=2.0)
    slow = fake_offer(80, 0.5, id="slow", gpu="NVIDIA RTX 4090")
    fast = fake_offer(80, 2.0, id="fast", gpu="NVIDIA H100 80GB HBM3")
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[slow, fast], budget=None, min_throughput=40)
    assert out["fits"] is True
    assert out["offer"]["id"] == "fast"  # cheaper 4090 is too slow, skipped
    assert out["min_throughput"] == 40


def test_min_throughput_no_fit_explains_the_fastest_available():
    insp = real_dims_inspection(24_000_000_000, bpp=2.0)
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[fake_offer(80, 0.5, id="o4090", gpu="NVIDIA RTX 4090")],
                               budget=None, min_throughput=200)
    assert out["fits"] is False
    assert "tok/s" in out["reason"]
    # The fastest fitting card is named with its estimate, so the user can set a
    # floor that works instead of guessing.
    assert out["nearest_offer"]["id"] == "o4090"
    assert out["nearest_offer"]["est_tok_s"] is not None
    assert any("min-throughput" in s for s in out["suggestions"])
    # Speed-blocked: do not suggest the VRAM fixes that cannot speed up decode.
    assert not any("reduzir contexto" in s for s in out["suggestions"])


def test_floor_and_budget_point_at_the_cheapest_fast_card_with_its_price():
    # A fast card exists but above budget; the reason must name it and its real
    # price, not fall through to a bogus "cheapest fit" below the current cap.
    insp = real_dims_inspection(24_000_000_000, bpp=2.0)
    slow_cheap = fake_offer(80, 0.5, id="slow", gpu="NVIDIA RTX 4090")  # ~17 tok/s
    fast_dear = fake_offer(80, 3.0, id="fast", gpu="NVIDIA H100 80GB HBM3")  # ~56 tok/s
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[slow_cheap, fast_dear], budget=1.0, min_throughput=40)
    assert out["fits"] is False
    assert out["nearest_offer"]["id"] == "fast"  # the one that clears the floor
    assert "3" in out["reason"] and "tok/s" in out["reason"]


def test_min_throughput_excludes_a_card_with_no_estimate():
    # An unknown-bandwidth card has no estimate; with a floor set it must not be
    # chosen as if it passed. The known fast card is picked instead.
    insp = real_dims_inspection(7_000_000_000, bpp=2.0)
    unknown_cheap = fake_offer(80, 0.1, id="mystery", gpu="Mystery Card")
    known_fast = fake_offer(80, 2.0, id="h100", gpu="NVIDIA H100 80GB HBM3")
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[unknown_cheap, known_fast], budget=None, min_throughput=60)
    assert out["offer"]["id"] == "h100"


def test_min_throughput_without_any_possible_estimate_is_refused():
    import pytest
    from gpu4agents.core.errors import ConfigError
    # VRAM can be sized (weight_gb is known), but with no parameter count there
    # is no active-param figure, so a floor cannot be honored: refuse it rather
    # than silently ignore it.
    insp = SimpleNamespace(
        repo_id="org/m", hf_api={}, weight_gb=15.0, total_params=None,
        bytes_per_param=2.0, n_hidden_layers=32, n_kv_heads=8, head_dim=128,
        agentic_min_vram_gb=lambda ctx, seqs, weight_gb_override=None: 50,
    )
    with pytest.raises(ConfigError, match="throughput"):
        build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                             offers=[fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")],
                             budget=None, min_throughput=60)


def test_params_billions_feeds_the_throughput_estimate():
    # A GGUF repo with no safetensors total: --params-billions must drive the
    # active-param count (and the MoE fraction), not leave the estimate blank.
    insp = moe_inspection(None, n_experts=128, n_active=8, bpp=2.0)
    out = build_recommendation(insp, model="org/moe-GGUF", context=8192, agents=1,
                               quant="Q4_K_M", offers=[fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")],
                               budget=None, params_billions=30.0)
    assert out["active_params_b"] == round(30.0 * insp.active_fraction, 2)
    assert out["offer"]["est_tok_s"] is not None


def hybrid_inspection(total_params, n_layers=64, interval=4, bpp=2.0):
    from gpu4agents.core.model_inspect import ModelInspection
    layer_types = (["linear_attention"] * (interval - 1) + ["full_attention"]) * (
        n_layers // interval)
    return ModelInspection(
        repo_id="xtools/qwensploit", revision="main", model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"], is_hybrid_attention=True,
        total_params=total_params, bytes_per_param=bpp,
        hf_config={"num_hidden_layers": n_layers, "num_attention_heads": 24,
                   "num_key_value_heads": 4, "head_dim": 256,
                   "full_attention_interval": interval, "layer_types": layer_types},
    )


def test_hybrid_model_fits_a_140gb_card_that_all_layers_would_reject():
    # The real Qwensploit case: 27B hybrid, 204800 context, 4 agents, served FP8.
    # Counting all 64 layers it needs ~300 GB ("no fit"); counting 16 it fits 140.
    insp = hybrid_inspection(27_000_000_000)
    offer = fake_offer(140, 3.52, id="h200nvl", gpu="NVIDIA H200 NVL")
    out = build_recommendation(insp, model="xtools/qwensploit", context=204800, agents=4,
                               quant="fp8", offers=[offer], budget=None)
    assert out["kv_layers"] == 16  # not 64
    assert out["fits"] is True
    assert out["offer"]["id"] == "h200nvl"
    # A safe max_num_seqs is proposed before renting, not vLLM's 1024 default.
    assert out["recommended_max_num_seqs"] == 4


def test_all_layers_sizing_would_reject_the_same_card():
    # Same model/card but sized as a dense 64-layer model (the old behaviour):
    # KV blows past 140 GB and it is reported as "no fit", confirming the fix is
    # what makes the difference.
    from gpu4agents.core.model_inspect import ModelInspection
    dense = ModelInspection(
        repo_id="x/dense", revision="main", total_params=27_000_000_000, bytes_per_param=2.0,
        hf_config={"num_hidden_layers": 64, "num_attention_heads": 24,
                   "num_key_value_heads": 4, "head_dim": 256})
    out = build_recommendation(dense, model="x/dense", context=204800, agents=4,
                               quant="fp8", offers=[fake_offer(140, 3.52, gpu="NVIDIA H200 NVL")],
                               budget=None)
    assert out["kv_layers"] == 64
    assert out["fits"] is False


def _mtp_inspection(total_params, bpp=2.0, mtp=True):
    from gpu4agents.core.model_inspect import ModelInspection
    cfg = {"num_hidden_layers": 48, "num_attention_heads": 32,
           "num_key_value_heads": 8, "head_dim": 128}
    if mtp:
        cfg["mtp_num_hidden_layers"] = 1
    return ModelInspection(repo_id="org/mtp", revision="main", total_params=total_params,
                           bytes_per_param=bpp, hf_config=cfg)


def test_fp8_and_mtp_rescue_a_throughput_floor_the_default_dtype_misses():
    # 27B bf16 on an H200 NVL (~4800 GB/s) estimates ~71 tok/s, below a 100 floor.
    # FP8 halves the bytes per token -> ~142, which clears it; the model ships MTP.
    insp = _mtp_inspection(27_000_000_000)
    offer = fake_offer(140, 3.52, id="h200nvl", gpu="NVIDIA H200 NVL")
    out = build_recommendation(insp, model="org/mtp", context=8192, agents=4, quant=None,
                               offers=[offer], budget=None, min_throughput=100)
    assert out["fits"] is False  # the default bf16 config does not clear the floor
    path = out["speedup_path"]
    assert path is not None
    assert path["quant"] == "fp8" and path["mtp"] is True
    assert path["offer"]["id"] == "h200nvl"
    assert path["est_tok_s"] >= 100
    assert path["vllm_args"]["quantization"] == "fp8"
    assert path["vllm_args"]["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 2}
    assert "max_num_seqs" not in path["vllm_args"]  # non-hybrid: do not pin batching
    assert any("FP8" in s or "fp8" in s for s in out["suggestions"])


def test_fp8_path_not_offered_on_a_card_with_no_fp8_support():
    # A Turing card (RTX 2070, compute 7.5) has no FP8 tensor cores; even if the
    # FP8 estimate would clear the floor, the path must not promise it.
    insp = _mtp_inspection(7_000_000_000, mtp=False)
    out = build_recommendation(insp, model="org/mtp", context=8192, agents=1, quant=None,
                               offers=[fake_offer(48, 0.2, gpu="NVIDIA RTX 2070")],
                               budget=None, min_throughput=20)
    assert out["speedup_path"] is None


def test_no_fp8_path_when_the_user_pinned_a_quant():
    insp = _mtp_inspection(27_000_000_000)
    out = build_recommendation(insp, model="org/mtp", context=8192, agents=4, quant="awq",
                               offers=[fake_offer(140, 3.52, gpu="NVIDIA H200 NVL")],
                               budget=None, min_throughput=100)
    assert out["speedup_path"] is None


def test_no_fp8_path_when_even_fp8_is_too_slow():
    insp = _mtp_inspection(27_000_000_000)
    out = build_recommendation(insp, model="org/mtp", context=8192, agents=4, quant=None,
                               offers=[fake_offer(140, 3.52, gpu="NVIDIA H200 NVL")],
                               budget=None, min_throughput=300)  # fp8 ~142 < 300
    assert out["speedup_path"] is None


def test_fp8_path_needs_an_fp8_capable_card():
    # A100 (compute 8.0) has no native FP8; a model where fp8 would clear the
    # floor still gets no path on it. (10B: bf16 ~81, fp8 ~163 on A100's 2039 GB/s.)
    insp = _mtp_inspection(10_000_000_000, mtp=False)
    out = build_recommendation(insp, model="org/mtp", context=8192, agents=1, quant=None,
                               offers=[fake_offer(80, 1.5, gpu="NVIDIA A100 80GB")],
                               budget=None, min_throughput=100)
    assert out["speedup_path"] is None


def test_negative_throughput_flags_are_rejected():
    import pytest
    from gpu4agents.core.errors import ConfigError
    insp = real_dims_inspection(7_000_000_000, bpp=2.0)
    offers = [fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")]
    for bad in ({"min_throughput": -1}, {"min_throughput": 0}, {"active_params_billions": -3}):
        with pytest.raises(ConfigError):
            build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                                 offers=offers, budget=None, **bad)


def test_active_params_billions_override_wins():
    insp = real_dims_inspection(30_000_000_000, bpp=2.0)
    out = build_recommendation(insp, model="org/m", context=8192, agents=1, quant=None,
                               offers=[fake_offer(80, 1.0, gpu="NVIDIA RTX 4090")],
                               budget=None, active_params_billions=3.0)
    assert out["active_params_b"] == 3.0
    assert out["offer"]["est_tok_s"] == 134  # 1008*0.8/(3*2)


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
    def provider_offers(limit=10):  # the real providers' floor filter, cheapest first
        floor = cfg.compute.gpu.min_vram_gb
        rows = sorted((o for o in offers if o["vram_gb"] >= floor),
                      key=lambda o: o["hourly_cost_usd"])
        return rows[:limit]

    eng = SimpleNamespace(config=cfg, offers=provider_offers)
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
    assert out["nearest_offer"] is None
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


def test_command_no_fit_by_vram_gives_numbered_suggestion(monkeypatch, tmp_path):
    import json
    # Through the real floor filter: no card reaches the needed VRAM, yet the
    # suggestions must still be sized against the biggest card.
    r = _invoke(monkeypatch, tmp_path, ["--model", "org/m", "--agents", "64"],
                real_dims_inspection(8_000_000_000, bpp=2.0),
                [fake_offer(24, 0.3), fake_offer(48, 0.8)])
    out = json.loads(r.stdout)
    assert out["fits"] is False and out["nearest_offer"] is None
    assert any(s.startswith("reduzir contexto para ate ") and "48" in s
               for s in out["suggestions"]), out["suggestions"]
    assert not out["suggestions"][0].startswith("subir")


def test_command_over_budget_exposes_nearest_offer(monkeypatch, tmp_path):
    import json
    r = _invoke(monkeypatch, tmp_path, ["--model", "org/m", "--budget", "0.5"],
                real_dims_inspection(8_000_000_000, bpp=2.0), [fake_offer(80, 1.2)])
    out = json.loads(r.stdout)
    assert out["fits"] is False and out["nearest_offer"]["id"] == "o80"


def test_params_without_quant_error_asks_for_quant():
    import pytest
    from gpu4agents.core.errors import ConfigError
    with pytest.raises(ConfigError, match="--quant"):
        build_recommendation(real_dims_inspection(None), model="org/m-GGUF", context=8192,
                             agents=1, quant=None, offers=[], budget=None, params_billions=8.0)
