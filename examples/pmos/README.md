# Qwen3.6 PMOS Implementation And Checks

This example implements three expert-offloading policies for
Qwen3.6-35B-A3B using the MLX 3-bit, group-64 checkpoint with BF16
scales/biases. It measures text-only decode with thinking disabled,
without MTP or multimodal inputs.

| Policy | Persistent experts | Miss execution |
|---|---|---|
| Fixed-Wait-then-GPU | Development-ranked fixed set | Wait for misses, then execute selected experts |
| Fixed-Ready-first | Same fixed set | Execute ready experts while misses load |
| Mutable-cross-layer-Ready-first | Same initial set, global LRU | Ready-first with bounded next-layer-router prefetch |

## Local Implementation

- [pack.py](pack.py): lossless, bounded-memory expert packing and provenance checks.
- [strategies.py](strategies.py): expert storage, residency, miss handling, and policy execution.
- [benchmark.py](benchmark.py): prepared state, memory monitoring, decode timing, and quick correctness checks.
- [test_cache.py](test_cache.py): CPU-only pack/cache tests with MLX stubbed.
- [check_expert.py](check_expert.py): independent selected-expert numerical check.

## Progress And Results

The PMOS results use process-local wiring and read-only GPU slab preparation
after every ranked cache reset. Preparation cost is recorded separately from
TPOT. Mutable-cross-layer-Ready-first also has reserved runtime headroom, and
prediction no longer reads IDs back at the current layer's tail. Layer i uses
the quantized router of layer i+2; layer i+1 consumes the prediction at its
existing synchronization point and starts prefetch after demand reads finish.
Prediction uses the existing GPU stream; this is deferred readback, not a
separate GPU compute stream. No predictor training is needed. The measured
results are in the main TPOT table and residency diagnostic report.

The asynchronous implementation and expert-count sweep are recorded separately
in `../../../m5-16g-results/qwen3.6-35b-a3b-3bit/ABLATIONS.md`; the main table
still contains the earlier implementation's measurements. `--prefetch-depth`
sets the predicted expert count (0 disables prediction, default 3).

See [PMOS_FIX.md](../../../m5-16g-results/qwen3.6-35b-a3b-3bit/PMOS_FIX.md)
for diagnostics and setup costs. PMOS records are under
`../../../m5-16g-results/qwen3.6-35b-a3b-3bit/`, named
`performance-<strategy>-<budget>GiB[-<run-id>].json`.

## Memory And Timing

The **10 and 14 GiB targets cover total process memory**, not expert-pool
capacity. The effective Metal ceiling is the smaller of the process target
minus the reserve and Metal's recommended working set. Resident weights,
state, allocator reserves, and scratch further reduce the expert pool.
PMOS sets the wired limit before allocation. RSS and physical footprint are
sampled with cooperative aborts; these targets are not kernel hard limits.

After a discarded shader warmup, each request restores prepared KV/RNN state
and resets to development-ranked, preloaded residency, then GPU-primes the
resident slab with `Slab.prime()`. This is not an empty cold-cache start.
The read-only prime preserves experts, cache keys, LRU order, and tokens.
`cache_reset_ms` and `resident_prime_ms` record setup outside decode timing.

The quick workload uses two evaluation prompts from ShareGPT and HumanEval,
with the Qwen chat template and the last 128 input IDs. Each request emits
32 tokens with 31 timed decode calls. TPOT excludes prefill and the first
token; it includes loop/telemetry overhead. Trailing prefetch drain is
reported separately. Three repetitions reverse prompt order in the middle
repetition. These quick checks do not establish full-workload performance.

## Commands

Run from the parent `pmos/` workspace, one level above `mlx-lm/`, using the
existing checkpoint, packed experts, and prepared state. These commands are
for reproduction, not a request to rerun or replace existing results.

```sh
.venv/bin/python mlx-lm/examples/pmos/benchmark.py run --strategy Fixed-Wait-then-GPU --budget-gib 10 --repeats 3 --run-id recheck
.venv/bin/python mlx-lm/examples/pmos/benchmark.py run --strategy Fixed-Ready-first --budget-gib 10 --repeats 3 --run-id recheck
.venv/bin/python mlx-lm/examples/pmos/benchmark.py run --strategy Mutable-cross-layer-Ready-first --budget-gib 10 --repeats 3 --run-id recheck
.venv/bin/python mlx-lm/examples/pmos/test_cache.py
.venv/bin/python mlx-lm/examples/pmos/check_expert.py
```

Use `--budget-gib 14` for the other target. Choose a fresh `--run-id` for
each additional measurement; existing result names are protected.
`check_expert.py` also refuses to overwrite an existing `expert-check.json`.

## Validation Scope

The nine CPU tests and independent expert check previously passed. The
expert check compares eight layer-0 experts against upstream SwitchGLU at
decode and prefill shapes; see
[expert-check.json](../../../m5-16g-results/qwen3.6-35b-a3b-3bit/expert-check.json).
The harness also checks greedy sequences and two-step logits/routes against
streamed Fixed-Wait MLX. These checks do not establish independent full-model
correctness. Requested read bytes do not establish physical SSD traffic.
