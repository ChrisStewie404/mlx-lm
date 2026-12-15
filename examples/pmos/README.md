# Qwen3.6 PMOS TPOT Quick Checks

The current matrix compares three PMOS policies, native JITEngine core API,
llama.cpp native MoE cache, and stock MLX-LM core API on Qwen3.6-35B-A3B.
PMOS, JIT, and stock MLX use the exact same MLX 3-bit group-64 checkpoint
(PMOS repacks experts with BF16 scales/biases). llama uses the same base model
in Q3_K_M GGUF, not bit-identical quantization. PMOS policies live in the local
`strategies.py`; these baselines have no DeepInfer dependency.

| PMOS policy | Persistent experts | Miss execution |
|---|---|---|
| Fixed-Wait-then-GPU | Development-ranked fixed set | Wait, then execute selected experts |
| Fixed-Ready-first | Identical fixed set | Execute ready experts while misses load |
| Mutable-cross-layer-Ready-first | Initially identical set, global LRU | Ready-first with bounded next-layer-router prefetch |

## Completed Round

All results are under `m5-16g-results/qwen3.6-35b-a3b-3bit/`.
The primary matrix has **12/12 configurations tested: 10 numeric cells,
60 timed requests, and two stock-MLX `memory_limit` outcomes**, not 12 throughput
successes. Stock MLX actually attempted native-API model loading and was killed
by the sampled process-memory watchdog at both 10 and 14 GiB. The older
`Upstream-Resident` header-only preflight is not this actual-load baseline.
The six PMOS cells have been replaced after a residency/protocol correction:
the old CPU cache reset occurred after shader warmup, leaving GPU first-use
work inside TPOT. Read `PMOS_FIX.md` for controlled diagnostics and setup costs.
The multi-second first-step stalls are removed; Mutable's 14 GiB mean remains
higher and noisier than 10 GiB. No samples were dropped to force a ranking.

## Commands

From `/Users/jyxc-dz-0101673/Desktop/pmos`, using the existing prepared state:

Relocation is complete: all 12 former top-level Python scripts are in `scripts/`.
Keep the workspace root as the working directory. The relocated entry points are:

- `scripts/native_api_bench.py`, `scripts/native_jit_bench.py`, `scripts/native_llama_bench.py`
- `scripts/complete_qwen_round.py`, `scripts/report_qwen_round.py`, `scripts/rerun_pmos_resident.py`
- `scripts/run_llama_monitored.py`, `scripts/download_assets.py`, `scripts/download_qwen.py`
- `scripts/download_qwen_gguf.py`, `scripts/inspect_pmos_memory.py`, `scripts/pmos_residency_report.py`

Implementation examples, including `benchmark.py`, `strategies.py`, `pack.py`,
and `check_expert.py`, stay in `mlx-lm/examples/pmos/`.
The nine loose llama CPU-smoke/watchdog `.json`, `.log`, and `.memory.jsonl`
files are now in `logs/`. For future watchdog runs, use output prefixes such as
`logs/name` or `$ROOT/logs/name`; bare prefixes are automatically routed to `logs/`.
Historical commands and paths recorded in JSON/results reports remain unchanged.

```sh
.venv/bin/python mlx-lm/examples/pmos/benchmark.py run --strategy Fixed-Wait-then-GPU --budget-gib 10 --repeats 3
.venv/bin/python mlx-lm/examples/pmos/benchmark.py run --strategy Fixed-Ready-first --budget-gib 10 --repeats 3
.venv/bin/python mlx-lm/examples/pmos/benchmark.py run --strategy Mutable-cross-layer-Ready-first --budget-gib 10 --repeats 3
.venv/bin/python scripts/native_api_bench.py --engine jit --budget-gib 10 --repeats 3 --run-id api --run
.venv/bin/python scripts/native_api_bench.py --engine mlx --budget-gib 10 --repeats 3 --run-id api --run
.venv/bin/python scripts/complete_qwen_round.py --retry-port-conflicts
.venv/bin/python scripts/report_qwen_round.py --write
.venv/bin/python mlx-lm/examples/pmos/benchmark.py summarize
```

Use `--budget-gib 14` for the other budget. These are reproduction commands,
not a request to rerun the completed round. Existing result names are protected.
`scripts/complete_qwen_round.py` schedules PMOS, API, and llama requests sequentially,
retains canonical completed/failed runs, and can retry port conflicts while
preserving their diagnostic records. Incomplete existing records need inspection.
For additional PMOS/API measurements, choose a fresh `--run-id recheck`.
Such noncanonical reruns are retained separately, **not silently averaged**.

The reporter `scripts/report_qwen_round.py` is authoritative and consumes canonical
`performance-*.json`, `native-api-*-api.json`, and repeated llama records.
Its `--write` and `benchmark.py summarize` produce the same `TPOT.md`,
`TPOT.csv`, and `tinyverification.json`, without changing raw results.
CLI/HTTP startup failures remain diagnostics, not evidence of unsupported models.

## Timing And Scope

All engines receive identical raw input IDs from `prompts/qwen3.6-eval.json`:
the first ShareGPT and HumanEval evaluation prompts, Qwen chat template,
thinking disabled, last 128 IDs. This is text-only, with no MTP and no MMV.
Each numeric cell is the mean of two prompts x three repetitions. Each request
emits 32 tokens spanning **31 timed decode calls/first-to-last intervals**;
TPOT excludes prefill and the first token, not an uncorrected 32-token rate.
PMOS includes loop/telemetry overhead and reports trailing prefetch drain
separately. Native records retain their engine-specific clock provenance.

PMOS restores prepared KV/RNN state and development-ranked residency after a
discarded one-call shader warmup. It then performs a read-only GPU cache scan
with `Slab.prime()` before timing. This does not alter any expert, cache key,
LRU order or token; `cache_reset_ms` and `resident_prime_ms` report setup cost
separately. All 31 decode calls remain timed. Native prefill populates caches naturally.
Native JIT uses the public core API without CLI headroom preflight, preserving
its runtime planner, effective caps, constructor warmup, and parent watchdog.
No native-engine modifications or OS-global memory changes are used.

The corrected PMOS campaign uses three fresh-process repetitions in balanced
policy/budget order and reverses prompt order in the middle round. Native
baseline JSON files are unchanged. `scripts/rerun_pmos_resident.py` preserves originals
and validates all new sessions before replacing the six canonical cells; its
existing campaign/archive guard prevents accidental reuse. Archived originals,
session data and A/B diagnostics live under the result directory's `diagnostics/`.

## Budgets And Checks

The 12-cell matrix uses **10/14 GiB total-process budget targets**, not expert
pool sizes. PMOS's effective Metal ceiling is
`min(process target - 1.25 GiB, Metal recommended working set)`, so the 14 GiB
target yields about **11.84 GiB**, not a 14 GiB expert pool. Resident weights,
allocator/state reserves, and scratch reduce the persistent pool further.
PMOS now sets `mx.set_wired_limit()` to its effective ceiling before allocation;
an allocator limit alone does not wire buffers. Cache capacities remain 5,639
and 8,049 slots. `--wired-mode unwired` and `--no-prime-resident` are diagnostic
controls, not the corrected comparison protocol. VM deltas are system-wide and
include trailing drain; they do not assign paging to an individual process.
RSS and physical footprint are sampled: PMOS aborts cooperatively and native
parents watch their children, including loading. These are not kernel hard
limits; overshoot between samples is possible. Raw files retain effective
settings, measured source paths/hashes, checkpoint provenance, and diagnostics.

The nine CPU tests and separate independent `check_expert.py` check completed
and passed; see `expert-check.json` for the latter's eight layer-0 experts
against upstream SwitchGLU at decode/prefill shapes. PMOS also checks greedy
sequences and two-step logits/routes against streamed Fixed-Wait MLX.
These checks do not establish independent full-model correctness or native
output equivalence. This is not a full-workload evaluation or a statistical
superiority claim; requested read bytes do not prove physical SSD traffic.
