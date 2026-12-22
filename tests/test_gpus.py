"""GPU catalog: memory bandwidth for throughput sizing."""

from __future__ import annotations

from gpu4agents.providers.gpus import memory_bandwidth_gbps, relative_speed


def test_bandwidth_for_known_cards():
    # Published figures, matched by the same substring logic as relative_speed.
    assert memory_bandwidth_gbps("NVIDIA RTX 4090") == 1008
    assert memory_bandwidth_gbps("NVIDIA A100 80GB PCIe") == 2039
    assert 3000 <= memory_bandwidth_gbps("NVIDIA H100 80GB HBM3") <= 3400


def test_h100_pcie_is_not_sized_as_the_faster_sxm():
    # A PCIe H100 moves ~2.0 TB/s, the SXM ~3.35; the longer needle must win so
    # a floor cannot pass a PCIe card on the SXM's bandwidth.
    assert memory_bandwidth_gbps("NVIDIA H100 PCIe 80GB") == 2000
    assert memory_bandwidth_gbps("NVIDIA H100 NVL") == 3900
    assert memory_bandwidth_gbps("NVIDIA H100 SXM5") == 3350


def test_unknown_card_falls_back_to_a_relative_speed_estimate():
    # An unlisted-for-bandwidth card still gets an estimate from its relative
    # speed, scaled to the RTX 4090's bandwidth, so sizing never has a hole.
    name = "NVIDIA RTX 4070 Ti"  # has a relative_speed entry, no explicit bandwidth
    bw = memory_bandwidth_gbps(name)
    assert bw is not None
    assert bw == round(relative_speed(name) * 1008)


def test_a_totally_unknown_card_is_none():
    assert memory_bandwidth_gbps("Totally Made Up GPU 9000") is None
