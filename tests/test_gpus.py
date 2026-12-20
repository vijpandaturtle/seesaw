"""Which GPU each of the target models (Gemma-2, Llama-3.2, Qwen2.5) runs on."""

from __future__ import annotations

from shared.gpus import GPU_LARGE, GPU_SMALL, gpu_for


def test_models_route_to_a_gpu_by_size():
    for name in ("google/gemma-2-2b", "meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-3B",
                 "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"):
        assert gpu_for(name) == GPU_SMALL, name
    for name in ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"):
        assert gpu_for(name) == GPU_LARGE, name
