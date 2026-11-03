# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import shutil
from pathlib import Path

from vllm import SamplingParams
from vllm.config import KVTransferConfig
from vllm.transformers_utils.utils import maybe_model_redirect


def test_mrv2_sync_kv_failure_restores_request_state(
    vllm_runner, tmp_path, monkeypatch, caplog, temporary_enable_log_propagate
):
    """A scheduler rollback must also restore MRV2's device-side progress."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    example_dir = (
        Path(__file__).resolve().parents[3]
        / "examples/disaggregated/kv_load_failure_recovery_offline"
    )
    monkeypatch.syspath_prepend(str(example_dir))
    model = maybe_model_redirect("Qwen/Qwen3-4B")

    def transfer(store, failure=False):
        return KVTransferConfig(
            kv_connector="LoadRecoveryExampleConnector"
            if failure
            else "ExampleConnector",
            kv_connector_module_path="load_recovery_example_connector"
            if failure
            else None,
            kv_role="kv_both",
            kv_load_failure_policy="recompute",
            kv_connector_extra_config={
                "shared_storage_path": str(store),
                "async_load": False,
            },
        )

    common = dict(
        dtype="bfloat16",
        enforce_eager=True,
        async_scheduling=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        max_model_len=2048,
        max_num_seqs=16,
        gpu_memory_utilization=0.3,
        seed=42,
        disable_log_stats=False,
    )
    prompts = [
        "Hi " * 1000 + "Hello, my name is",
        "Hi " * 1000 + "The capital of France is",
        "Hey " * 500 + "Your name is",
        "Hey " * 500 + "The capital of China is",
    ]
    snapshot = tmp_path / "prefill"
    with vllm_runner(
        model,
        **common,
        max_num_batched_tokens=2048,
        kv_transfer_config=transfer(snapshot),
    ) as runner:
        prefill = runner.llm.generate(
            prompts, SamplingParams(temperature=0, max_tokens=1), use_tqdm=False
        )
        decode_prompts = [
            {"prompt_token_ids": out.prompt_token_ids + list(out.outputs[0].token_ids)}
            for out in prefill
        ]

    params = SamplingParams(temperature=0, top_p=0.95, max_tokens=10)
    results = []
    for name, failure in [("reference", False), ("recovered", True)]:
        store = tmp_path / name
        shutil.copytree(snapshot, store)
        with vllm_runner(
            model,
            **common,
            max_num_batched_tokens=64,
            kv_transfer_config=transfer(store, failure),
        ) as runner:
            outputs = runner.llm.generate(decode_prompts, params, use_tqdm=False)
            assert len(outputs) == 4
            assert all(out.metrics is not None for out in outputs)
            assert all(out.metrics.num_preemptions == 0 for out in outputs)
            results.append([list(out.outputs[0].token_ids) for out in outputs])

    (tmp_path / "tokens.json").write_text(json.dumps(results))
    assert "Recovered from KV load failure" in caplog.text
    assert results[1] == results[0]
