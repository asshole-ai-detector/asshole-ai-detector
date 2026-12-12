"""CLI checks of scripts/rag_latency_check.py (RAG-05) with stubs; no model, GPU or index."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/rag_latency_check.py"


def load_script():
    # Patch through main.__globals__: run_path returns only a copy of the globals.
    return runpy.run_path(str(SCRIPT), run_name="not_main")["main"].__globals__


def run_main(script, monkeypatch, tmp_path, *extra):
    argv = [
        "rag_latency_check.py",
        "--prepared-dir", str(tmp_path / "prepared"),
        "--output-dir", str(tmp_path / "out"),
        "--device", "cpu",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    script["main"]()


def prepared(development_ids, held_out_ids=()):
    return SimpleNamespace(
        splits=SimpleNamespace(
            development=[SimpleNamespace(post_id=post_id) for post_id in development_ids],
            manifest=SimpleNamespace(held_out_ids=set(held_out_ids)),
        ),
        report={"semantic_near_duplicate_scan": "completed"},
    )


@pytest.mark.parametrize("size", ["0", "-1"])
def test_sample_size_must_be_positive(monkeypatch, tmp_path, size):
    with pytest.raises(SystemExit):
        run_main(load_script(), monkeypatch, tmp_path, "--sample-size", size)


def test_non_empty_output_dir_is_refused(monkeypatch, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "latency_report.json").write_text("{}")
    with pytest.raises(SystemExit):
        run_main(load_script(), monkeypatch, tmp_path)


def test_query_sample_uses_development_and_stops_on_golden_overlap():
    select_queries = load_script()["select_queries"]
    ids = [f"d{number}" for number in range(10)]

    development, warmup, measured = select_queries(prepared(ids), warmup=2, sample_size=5, seed=42)
    assert (len(warmup), len(measured)) == (2, 5)
    assert set(warmup + measured) <= set(development)

    with pytest.raises(ValueError, match="Golden"):
        select_queries(prepared(ids, held_out_ids=ids), warmup=0, sample_size=3, seed=42)


def test_semantic_audit_is_forwarded_to_open_index(monkeypatch, tmp_path):
    script = load_script()
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    seen = {}

    class Stop(Exception):
        pass

    def fake_open_index(prepared_dir, index_root, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setitem(script, "load_prepared", lambda path, strict: prepared(["d1", "d2", "d3", "d4"]))
    monkeypatch.setitem(script, "load_qwen3_embedder", lambda config, device: SimpleNamespace())
    monkeypatch.setitem(script, "load_qwen3_reranker", lambda config, device: lambda pairs: [])
    monkeypatch.setitem(script, "open_index", fake_open_index)
    audit = tmp_path / "semantic_selection_audit.json"

    with pytest.raises(Stop):
        run_main(script, monkeypatch, tmp_path, "--sample-size", "2", "--warmup", "1",
                 "--semantic-audit", str(audit))
    assert seen["semantic_audit"] == audit


def test_gpu_memory_only_for_the_cuda_device_in_use():
    script = load_script()
    calls = []

    def memory(index):
        calls.append(index)
        return 2**20

    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            memory_allocated=memory,
            max_memory_allocated=memory,
            max_memory_reserved=memory,
        )
    )

    assert script["gpu_memory_mb"](torch, "cpu") is None
    assert script["gpu_memory_mb"](torch, "cuda:1") == {
        "allocated_mb": 1.0, "peak_allocated_mb": 1.0, "peak_reserved_mb": 1.0,
    }
    assert set(calls) == {1}
    assert script["cuda_index"]("cuda") == 0
