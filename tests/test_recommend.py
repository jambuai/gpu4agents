from types import SimpleNamespace

from gpu4agents.cli.recommend import build_recommendation


def fake_offer(vram, price, id=None, gpu="GPU", region="us"):
    return {"id": id or f"o{vram}", "gpu": gpu, "count": 1, "vram_gb": vram,
            "disk_gb": 100, "hourly_cost_usd": price, "region": region}


def fake_inspection(min_vram_needed, weight_gb=15.0):
    # 32 layers, 8 kv heads, head_dim 128 -> 131072 bytes/token of KV.
    return SimpleNamespace(
        repo_id="org/m", weight_gb=weight_gb, total_params=int(weight_gb * 1e9 / 2),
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
    assert {"weights_gb", "kv_cache_gb", "vram_needed_gb", "engine"} <= out.keys()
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
