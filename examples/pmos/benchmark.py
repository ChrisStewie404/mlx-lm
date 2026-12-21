"""Small, total-process-budgeted Qwen3.6 TPOT comparison (not a serving test)."""

import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import statistics as st
import struct
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# Select the unmodified checkout before *any* mlx_lm import, including strategies.
UPSTREAM = any(a in ("Upstream-Resident", "--strategy=Upstream-Resident") for a in sys.argv)
sys.path.insert(0, str(ROOT / ("mlx-lm-upstream" if UPSTREAM else "mlx-lm")))
sys.path.insert(0, str(ROOT / "scripts"))

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache
from mlx_lm.models.qwen3_5 import Model, ModelArgs
from mlx_lm.utils import load_model, load_tokenizer
from run_llama_monitored import RUsageInfoV0
from strategies import ExpertLayout, ExpertPool, OffloadedSwitch, STRATEGIES

MODEL = ROOT / "models/Qwen3.6-35B-A3B-3bit-MLX"
PACKED = MODEL.with_name(MODEL.name + "-packed")
STATE = ROOT / ".qwen-state"
RESULTS = ROOT / "m5-16g-results/qwen3.6-35b-a3b-3bit"
PROMPTS = ROOT / "prompts/qwen3.6-eval.json"
CHOICES = (*STRATEGIES, "Upstream-Resident")
GIB, MIB = 1024**3, 1024**2
# Measured at 10 and 14 GiB (see SLOTS.md): the sampled process peak above the
# resident weights plus the persistent expert pool is about 200 MiB.
NON_MLX_OVERHEAD = 144 * MIB   # process memory outside MLX, measured 129 MiB
MLX_CACHE_LIMIT = 80 * MIB     # mx.set_cache_limit; measured cache peak 71 MiB
STATE_TRANSIENT = 16 * MIB     # activations above the saved prompt state
SAFETY_MARGIN = 256 * MIB      # explicit headroom never allocated to the pool
# Measured cliff at 14 GiB: once MLX peak active memory crosses 95% of Metal's
# recommended working set, decode slows by about 30% (7,900 slots fast at
# 12.076 GB peak; 8,000 slots slow at 12.181 GB). Adding 32 MB of MLX memory to
# the fast 7,900-slot run reproduces the slowdown; adding 150 MB of host memory
# does not, so the cap applies to MLX active memory only.
METAL_WORKING_SET_FRACTION = 0.95
TOLERANCE = 0.02
NOTES = [
    "Two evaluation prompts: first ShareGPT and first HumanEval; last 128 Qwen chat-template IDs, thinking disabled.",
    "32 emitted tokens = prefill's pending first token plus 31 decode calls; no generated warm prefix.",
    "TPOT excludes prefill/first token and trailing prefetch drain; includes per-step process sampling and loop overhead.",
    "PMOS restores the same KV/RNN state and development-ranked resident set after discarded shader warmup.",
    "After CPU cache reset, read-only GPU preparation is excluded from TPOT and reported as resident_prime_ms.",
    "Native engines build caches naturally during prefill; their initial resident sets are not the PMOS reset set.",
    "Reference is streamed Fixed-Wait MLX numerics, not an independent upstream end-to-end oracle.",
    "Two-step policy consistency and greedy sequence checks are not independent expert-kernel validation.",
    "RSS and physical footprint are sampled, not kernel hard caps; excursions between samples can be missed.",
    "MLX-owned cache storage is wired within the existing Metal recommendation; no system-wide wired-limit changes.",
    "F_NOCACHE/requested reads do not prove physical SSD traffic. VM deltas are system-wide, not process-attributed.",
    "Native clocks/HTTP arrival clocks and checkpoint quantization can differ; retain each baseline's provenance.",
]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def vm_snapshot():
    """Phase-aligned global counters, collected outside the timed region."""
    text = subprocess.check_output(["vm_stat"], text=True, timeout=10)
    counters = {name.strip().lower().replace(" ", "_"): int(value)
                for name, value in re.findall(r"^([^:\n]+):\s+(\d+)\.", text, re.MULTILINE)}
    selected = {name: counters[name] for name in
                ("pageins", "pageouts", "swapins", "swapouts", "compressions", "decompressions")}
    selected["page_bytes"] = int(re.search(r"page size of (\d+) bytes", text)[1])
    return selected


def environment():
    versions = {}
    for name in ("mlx", "mlx-lm", "numpy", "transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"os": platform.platform(), "python": sys.version, "executable": sys.executable,
            "libraries": versions, "model_module": sys.modules[Model.__module__].__file__,
            "source_sha256": {name: fingerprint(Path(__file__).with_name(name))
                              for name in ("benchmark.py", "strategies.py")}}


class ProcessMonitor:
    """CPU-only telemetry thread; the main thread aborts at step/layer boundaries."""

    def __init__(self, limit):
        if sys.platform != "darwin":
            raise RuntimeError("Physical-footprint monitoring requires macOS")
        self.limit = limit
        self.lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        self.lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.lib.proc_pid_rusage.restype = ctypes.c_int
        self.lock, self.stop_event = threading.Lock(), threading.Event()
        self.previous = time.monotonic()
        self.data = {"enforcement": "sampled-cooperative-abort-NOT-hard-cap", "interval_s": 0.02,
                     "metric": "max(process RSS, process physical footprint)", "samples": 0,
                     "peak_rss_bytes": 0, "peak_footprint_bytes": 0,
                     "max_sample_gap_s": 0, "abort_reason": None}
        self.sample()
        self.check()
        self.thread = threading.Thread(target=self._watch, daemon=True, name="pmos-memory")
        self.thread.start()

    def sample(self):
        with self.lock:
            usage = RUsageInfoV0()
            if self.lib.proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)):
                self.data["abort_reason"] = f"telemetry_failed: errno={ctypes.get_errno()}"
            else:
                now = time.monotonic()
                self.data["samples"] += 1
                self.data["max_sample_gap_s"] = max(self.data["max_sample_gap_s"], now - self.previous)
                self.previous = now
                for field, value in (("rss_bytes", usage.resident_size),
                                     ("footprint_bytes", usage.phys_footprint)):
                    self.data[field] = value
                    self.data["peak_" + field] = max(self.data["peak_" + field], value)
                    if value > self.limit:
                        self.data["abort_reason"] = "process_memory_ceiling_exceeded"
            return dict(self.data)

    def _watch(self):
        while not self.stop_event.wait(0.02):
            self.sample()

    def check(self, sample=False):
        if sample:
            self.sample()
        if self.data["abort_reason"]:
            raise MemoryError(self.data["abort_reason"])

    def close(self):
        self.stop_event.set()
        self.thread.join()
        return self.sample()


class TraceSwitch(nn.Module):
    def __init__(self, inner, monitor, counts=None):
        super().__init__()
        self._inner, self._monitor, self._counts = inner, monitor, counts
        self._last_ids = None
        self.enabled = False

    def __call__(self, x, indices):
        self._monitor.check()
        if self.enabled:
            self._last_ids = indices.reshape(-1).tolist()
            if self._counts is not None:
                self._counts.update(self._last_ids)
        return self._inner(x, indices)


def cache_arrays(cache):
    return [value for _, value in tree_flatten([c.state for c in cache]) if isinstance(value, mx.array)]


def step(model, cache, token, monitor):
    logits = model(mx.array([[token]], dtype=mx.uint32), cache=cache)[0, -1]
    next_token = mx.argmax(logits)
    mx.eval(next_token, logits, *cache_arrays(cache))
    token = int(next_token.item())
    monitor.check(sample=True)
    return token, logits


def prefill(model, ids, monitor):
    cache = make_prompt_cache(model)
    for start in range(0, len(ids), 8):
        logits = model(mx.array([ids[start:start + 8]], dtype=mx.uint32), cache=cache)[0, -1]
        mx.eval(logits, *cache_arrays(cache))
        mx.synchronize()
        monitor.check(sample=True)
    return cache, int(mx.argmax(logits).item())


def drain(pool):
    if pool is not None:
        pool.drain()
    mx.synchronize()


def ledger_entry(label, monitor, allocation):
    """Record every measured memory component against the total-process cap."""
    sample = monitor.sample()
    effective = allocation.get("effective_mlx_limit_bytes", monitor.limit)
    peak = mx.get_peak_memory()
    process_peak = max(sample["peak_rss_bytes"], sample["peak_footprint_bytes"])
    stride = allocation.get("slot_stride_bytes") or 0
    entry = {"label": label, "process_cap_bytes": monitor.limit,
             "mlx_active_bytes": mx.get_active_memory(), "mlx_peak_bytes": peak,
             "mlx_cache_bytes": mx.get_cache_memory(), "mlx_limit_bytes": effective,
             "process_rss_bytes": sample["rss_bytes"],
             "process_footprint_bytes": sample["footprint_bytes"],
             "peak_rss_bytes": sample["peak_rss_bytes"],
             "peak_footprint_bytes": sample["peak_footprint_bytes"],
             "process_peak_headroom_bytes": monitor.limit - process_peak,
             "mlx_peak_headroom_bytes": effective - peak,
             "non_mlx_peak_bytes": process_peak - peak,
             "process_headroom_slots": (monitor.limit - process_peak) // stride if stride else None}
    allocation.setdefault("ledger", []).append(entry)
    return entry


def print_ledger(report):
    allocation = report.get("allocation", {})
    for entry in allocation.get("ledger", []):
        print("ledger " + " ".join(f"{k}={v}" for k, v in entry.items()), flush=True)
    for key in ("safety_margin_bytes", "non_mlx_overhead_bytes", "effective_mlx_limit_bytes",
                "metal_working_set_cap_bytes", "active_budget_bytes",
                "allocator_reserve_bytes", "state_transient_reserve_bytes",
                "saved_prefill_state_bytes", "scratch_bytes", "resident_mlx_active_bytes",
                "formula_slots", "slots", "slot_stride_bytes", "pool_allocated_bytes",
                "estimated_process_bytes", "estimated_process_headroom_bytes",
                "estimated_process_with_reserves_bytes"):
        if key in allocation:
            print(f"ledger_reserve {key}={allocation[key]}", flush=True)


def load_runtime(strategy, budget_gib, monitor, allocation, saved_state_bytes=0,
                 wired_mode="resident", safety_margin_mib=256, prefetch_depth=3,
                 capacity_slots=None):
    total = budget_gib * GIB
    recommended = int(mx.device_info()["max_recommended_working_set_size"])
    safety_margin = safety_margin_mib * MIB
    working_set_cap = int(recommended * METAL_WORKING_SET_FRACTION)
    mlx_total_limit = total - safety_margin - NON_MLX_OVERHEAD
    active_budget = min(mlx_total_limit - MLX_CACHE_LIMIT, working_set_cap)
    mlx_limit = active_budget + MLX_CACHE_LIMIT
    state_reserve = saved_state_bytes + STATE_TRANSIENT
    allocation.update(requested_process_limit_bytes=total, safety_margin_bytes=safety_margin,
                      metal_recommended_bytes=recommended,
                      metal_working_set_cap_bytes=working_set_cap,
                      active_budget_bytes=active_budget,
                      effective_mlx_limit_bytes=mlx_limit,
                      non_mlx_overhead_bytes=NON_MLX_OVERHEAD,
                      allocator_reserve_bytes=MLX_CACHE_LIMIT,
                      state_transient_reserve_bytes=state_reserve,
                      saved_prefill_state_bytes=saved_state_bytes)
    mx.set_memory_limit(mlx_limit)
    mx.set_cache_limit(MLX_CACHE_LIMIT)
    # An allocator ceiling does not keep weights resident. Wire MLX-owned buffers
    # before allocating the cache, as the native JITEngine does; never raise sysctl.
    wired = min(mlx_limit, recommended) if wired_mode == "resident" else 0
    previous_wired = mx.set_wired_limit(wired)
    allocation.update(wired_mode=wired_mode, wired_limit_bytes=wired,
                      previous_wired_limit_bytes=previous_wired)
    if strategy == "Upstream-Resident":
        if not UPSTREAM:
            raise RuntimeError("Resident control requires a fresh CLI process selecting the upstream checkout")
        model, _ = load_model(MODEL)
        monitor.check(sample=True)
        return model, None

    layout = ExpertLayout(json.loads((PACKED / "layout.json").read_text()))
    if (layout.layers, layout.experts, layout.top_k, layout.hidden_size,
            layout.intermediate_size, layout.bits, layout.group_size, layout.scale_dtype) != (
            40, 256, 8, 2048, 512, 3, 64, "bfloat16"):
        raise ValueError("Expected the Qwen3.6 BF16-scale 3-bit pack, not another model")

    class StreamedModel(Model):
        def __init__(self, config):
            super().__init__(config)
            # No expert slab exists while the loader materializes resident weights.
            self._pool = None
            for i, layer in enumerate(self.layers):
                layer.mlp.switch_mlp = OffloadedSwitch(None, i)

    model, _ = load_model(PACKED, get_model_classes=lambda config: (StreamedModel, ModelArgs))
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    resident = mx.get_active_memory()
    scratch = layout.top_k * layout.payload_nbytes
    allowance = active_budget - resident - state_reserve - scratch
    formula_slots = allowance // layout.stride
    if capacity_slots is not None:
        allowance = capacity_slots * layout.stride
    allocation.update(resident_mlx_active_bytes=resident, scratch_bytes=scratch,
                      requested_persistent_pool_bytes=allowance, formula_slots=formula_slots)
    monitor.check(sample=True)
    if allowance < 0:
        raise MemoryError("Resident weights and explicit reserves leave no expert-pool allowance")
    pool = ExpertPool(PACKED, allowance / MIB, strategy, prefetch_depth=prefetch_depth)
    try:
        model._pool = pool
        for layer in model.layers:
            layer.mlp.switch_mlp._pool = pool
        for layer, following in zip(model.layers, model.layers[2:]):
            # Bind only after quantization/loading; never construct a float router copy.
            # Two layers ahead: the prediction is read at the next layer and must still
            # precede its target.
            layer.mlp.switch_mlp._skip_gate = following.mlp.gate
        estimated = resident + pool.allocated_bytes + MLX_CACHE_LIMIT + state_reserve
        estimated_process = estimated + NON_MLX_OVERHEAD
        allocation.update(slots=pool.capacity, persistent_pool_bytes=pool.capacity * layout.payload_nbytes,
                          slot_stride_bytes=layout.stride, expert_payload_bytes=layout.payload_nbytes,
                          pool_allocated_bytes=pool.allocated_bytes,
                          estimated_mlx_with_reserves_bytes=estimated,
                          estimated_process_bytes=estimated_process,
                          estimated_process_headroom_bytes=total - estimated_process,
                          estimated_process_with_reserves_bytes=estimated_process + safety_margin,
                          unallocated_mlx_headroom_bytes=mlx_limit - estimated)
        monitor.check(sample=True)
        ledger_entry("pool_allocated", monitor, allocation)
        return model, pool
    except BaseException:
        pool.close()
        raise


def provenance():
    source_hash = fingerprint(MODEL / "manifest.json")
    packed = json.loads((PACKED / "manifest.json").read_text())
    if packed.get("complete") is not True or packed["source"]["manifest_sha256"] != source_hash:
        raise ValueError("Packed checkpoint is incomplete or belongs to a different source")
    return {"model_manifest_sha256": source_hash,
            "packed_manifest_sha256": fingerprint(PACKED / "manifest.json")}


def resident_preflight(budget_gib):
    """Read tensor headers, never weights; shard file sizes include non-weight headers."""
    manifest = json.loads((MODEL / "manifest.json").read_text())
    payload = 0
    for entry in manifest["files"]:
        if not entry["path"].endswith(".safetensors"):
            continue
        path = MODEL / entry["path"]
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Incomplete checkpoint shard: {path.name}")
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length < 100_000_000:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(stream.read(length))
        for name, tensor in header.items():
            if name != "__metadata__" and not name.startswith(("mtp.", "model.visual.", "vision_tower.")):
                begin, end = tensor["data_offsets"]
                payload += end - begin
    if not payload:
        raise ValueError("No checkpoint tensor payload found")
    return {"architecture_supported": True, "checkpoint_weight_file_bytes": manifest["weight_bytes"],
            "resident_weight_floor_bytes": payload, "requested_process_limit_bytes": budget_gib * GIB,
            "feasible_weight_floor": payload <= budget_gib * GIB, "allocated_model": False}


def prepare(args):
    # A failed preparation is retained for diagnosis, not silently reused.
    if STATE.exists() or PROMPTS.exists() or any(
            (ROOT / f"prompts/qwen3.6-case-{i}.json").exists() for i in range(2)):
        raise FileExistsError("Qwen state/prompts already exist; preserve or move them explicitly")
    pins = provenance()
    STATE.mkdir()
    report = {"schema": 2, "status": "preparing", "tokens": args.tokens, "prompt_cap": 128,
              "prefill_batch": 8, "calibration_decode_calls_per_dev": 4,
              "generated_warmup_prefix_tokens": 0, "oracle": "streamed Fixed-Wait MLX",
              "template": "single user, generation prompt, enable_thinking=False; retain last128 IDs",
              "environment": environment(), "notes": NOTES, "dev": [], "cases": [],
              "allocation": {}, **pins}
    pool = monitor = None
    try:
        monitor = ProcessMonitor(10 * GIB)
        tokenizer = load_tokenizer(MODEL)
        report["eos"] = sorted(tokenizer.eos_token_ids)
        model, pool = load_runtime(STRATEGIES[0], 10, monitor, report["allocation"])
        counts = [Counter() for _ in model.layers]
        traces = [TraceSwitch(layer.mlp.switch_mlp, monitor, count)
                  for layer, count in zip(model.layers, counts)]
        for layer, trace in zip(model.layers, traces):
            layer.mlp.switch_mlp = trace
        ranking = [[l, e] for l in range(pool.layout.layers) for e in range(pool.layout.experts)]
        pool.initialize(ranking)
        for split in ("dev", "eval"):
            if split == "eval":
                ranking.sort(key=lambda pair: (-counts[pair[0]][pair[1]], *pair))
                report["ranking"] = ranking
                for trace in traces:
                    trace._counts = None
            for source in ("sharegpt", "humaneval"):
                with (ROOT / "prompts" / f"{source}-{split}.jsonl").open() as stream:
                    row = json.loads(next(line for line in stream if line.strip()))
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)[-128:]
                if not ids or any(type(t) is not int or t < 0 for t in ids):
                    raise ValueError("Invalid tokenized prompt")
                info = {"source": source, "id": row["id"], "prompt_ids": ids,
                        "rendered_prompt": tokenizer.decode(ids), "prompt_ids_sha256": ids_hash(ids)}
                pool.initialize(ranking)
                cache, token = prefill(model, ids, monitor)
                pool.reset_after_prefill()
                if split == "dev":
                    for trace in traces:
                        trace.enabled = True
                    for _ in range(4):
                        token, logits = step(model, cache, token, monitor)
                    for trace in traces:
                        trace.enabled = False
                    report["dev"].append({**info, "decode_calls": 4})
                    del logits
                else:
                    name = f"case-{len(report['cases'])}"
                    cache_path = STATE / f"{name}.safetensors"
                    save_prompt_cache(str(cache_path), cache)
                    state_bytes = sum(a.nbytes for a in cache_arrays(cache))
                    expected, checks = [token], {}
                    for i in range(args.tokens - 1):
                        if token in report["eos"]:
                            raise ValueError(f"First {source} eval prompt ends early; cannot compare fixed {args.tokens} tokens")
                        for trace in traces:
                            trace.enabled = i < 2
                        token, logits = step(model, cache, token, monitor)
                        expected.append(token)
                        if i < 2:
                            checks[f"logits{i}"] = logits
                            checks[f"routes{i}"] = mx.array([t._last_ids for t in traces])
                    for trace in traces:
                        trace.enabled = False
                    check_path = STATE / f"{name}-checks.safetensors"
                    mx.save_safetensors(str(check_path), checks)
                    report["cases"].append({**info, "name": name, "pending": expected[0],
                                            "expected": expected, "prefill_state_bytes": state_bytes,
                                            "cache_sha256": fingerprint(cache_path),
                                            "checks_sha256": fingerprint(check_path)})
                    del checks, logits
                drain(pool)
                del cache
                gc.collect()
                monitor.check(sample=True)
        report["memory"] = monitor.close()
        monitor = None
        if report["memory"]["abort_reason"]:
            raise MemoryError(report["memory"]["abort_reason"])
        shared = {"schema": 1, "model": MODEL.name, "tokens": args.tokens,
                  "enable_thinking": False, "prompt_cap": 128,
                  "cases": [{k: c[k] for k in ("name", "source", "prompt_ids", "id", "rendered_prompt")}
                            for c in report["cases"]]}
        for i, case in enumerate(shared["cases"]):
            write_json(ROOT / f"prompts/qwen3.6-case-{i}.json", case)
        write_json(PROMPTS, shared)
        report.update(status="complete", shared_prompts_sha256=fingerprint(PROMPTS))
        write_json(STATE / "manifest.json", report)
        print(f"Prepared two Qwen cases with {args.tokens} emitted tokens; no resident reference loaded.")
        return 0
    except BaseException as exc:
        report.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if pool is not None:
            pool.close()
        if monitor is not None:
            report["memory"] = monitor.close()
        write_json(STATE / "prepare.json", report)


def restored_cache(case):
    cache = load_prompt_cache(str(STATE / f"{case['name']}.safetensors"))
    mx.eval(*cache_arrays(cache))
    return cache


def summary(rows):
    steps = sorted(t for row in rows for t in row["step_ms"])
    means = [st.mean(r["tpot_ms"] for r in rows if r["repeat"] == repeat)
             for repeat in sorted({r["repeat"] for r in rows})]
    return {"requests": len(rows), "emitted_tokens": sum(r["emitted_tokens"] for r in rows),
            "decode_calls": len(steps), "mean_tpot_ms": st.mean(r["tpot_ms"] for r in rows),
            "median_step_ms": st.median(steps), "p95_step_ms": steps[math.ceil(.95 * len(steps)) - 1],
            "repeat_means_ms": means, "repeat_mean_stdev_ms": st.stdev(means) if len(means) > 1 else None}


def run(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = f"-{args.run_id}" if args.run_id else ""
    path = RESULTS / f"performance-{args.strategy}-{args.budget_gib}GiB{suffix}.json"
    # Reserve the result name before doing any model work.
    with path.open("x") as stream:
        stream.write('{}\n')
    report = {"schema": 2, "strategy": args.strategy, "budget_gib": args.budget_gib,
              "requested_process_cap_bytes": args.budget_gib * GIB, "run_id": args.run_id or "default",
              "architecture_supported": True, "environment": environment(), "notes": NOTES,
              "status": "running", "allocation": {}, "rows": [], "quick_correctness": [],
              "tolerance_maxabs": TOLERANCE, "timing_protocol": "gpu-prepared-resident-cache-v2",
              "repeats": args.repeats, "repeat_start": args.repeat_start,
              "prefetch_depth": args.prefetch_depth}
    pool = monitor = None
    try:
        if args.strategy == "Upstream-Resident":
            report["preflight"] = resident_preflight(args.budget_gib)
            if not report["preflight"]["feasible_weight_floor"]:
                report.update(status="rejected_budget_preflight", error=(
                    "Original checkpoint weight payload alone exceeds the total-process cap; "
                    "architecture supported, model not allocated, no performance measurement."))
                print(report["error"])
                return 1
        manifest = json.loads((STATE / "manifest.json").read_text())
        if manifest.get("schema") != 2 or manifest.get("status") != "complete":
            raise ValueError("Need complete Qwen prepared state")
        if any(manifest[k] != v for k, v in provenance().items()):
            raise ValueError("Prepared checkpoint provenance changed")
        if fingerprint(PROMPTS) != manifest["shared_prompts_sha256"]:
            raise ValueError("Shared native prompt IDs changed")
        for case in manifest["cases"]:
            for suffix, key in (("", "cache_sha256"), ("-checks", "checks_sha256")):
                if fingerprint(STATE / f"{case['name']}{suffix}.safetensors") != case[key]:
                    raise ValueError("Prepared KV/RNN state or reference checks changed")
        report.update(state_sha256=fingerprint(STATE / "manifest.json"), tokens=manifest["tokens"])
        monitor = ProcessMonitor(args.budget_gib * GIB)
        model, pool = load_runtime(args.strategy, args.budget_gib, monitor, report["allocation"],
                                   max(c["prefill_state_bytes"] for c in manifest["cases"]), args.wired_mode,
                                   args.safety_margin_mib, args.prefetch_depth, args.capacity_slots)
        traces = [TraceSwitch(layer.mlp.switch_mlp, monitor) for layer in model.layers]
        for layer, trace in zip(model.layers, traces):
            layer.mlp.switch_mlp = trace
        first = manifest["cases"][0]
        if pool is not None:
            pool.initialize(manifest["ranking"])
        cache = restored_cache(first)
        step(model, cache, first["pending"], monitor)  # Discarded shader warmup; never shifts the measured prefix.
        drain(pool)
        del cache
        ledger_entry("after_warmup", monitor, report["allocation"])
        for repeat in range(args.repeat_start, args.repeat_start + args.repeats):
            cases = manifest["cases"] if repeat % 2 == 0 else list(reversed(manifest["cases"]))
            for case in cases:
                cache = restored_cache(case)
                reset_start = time.perf_counter()
                if pool is not None:
                    pool.initialize(manifest["ranking"])
                reset_ms = (time.perf_counter() - reset_start) * 1000
                prime_start = time.perf_counter()
                if pool is not None and args.prime_resident:
                    pool.slab.prime()
                prime_ms = (time.perf_counter() - prime_start) * 1000
                monitor.check(sample=True)
                before = dict(pool.stats) if pool is not None else {}
                vm_before = vm_snapshot()
                token, generated, times = case["pending"], [case["pending"]], []
                # Diagnostic sampling runs between steps, never inside a timed interval.
                diagnostics, previous = [], dict(pool.stats) if pool is not None else {}
                start = time.perf_counter()
                for _ in range(manifest["tokens"] - 1):
                    tick = time.perf_counter()
                    token, logits = step(model, cache, token, monitor)
                    times.append((time.perf_counter() - tick) * 1000)
                    generated.append(token)
                    if args.step_diagnostics and pool is not None:
                        current = dict(pool.stats)
                        diagnostics.append({"step": len(times) - 1, "ms": times[-1],
                                            "pending": len(pool.pending), "entries": len(pool.entries),
                                            **{k: current.get(k, 0) - previous.get(k, 0)
                                               for k in ("hits", "misses", "demand_reads", "prefetch_reads",
                                                         "prefetch_used", "prefetch_late", "prefetch_wasted",
                                                         "prefetch_skipped", "evictions", "io_wait_s")}})
                        previous = current
                end = time.perf_counter()
                drain(pool)
                drained = time.perf_counter()
                monitor.check(sample=True)
                vm_after = vm_snapshot()
                stats = dict(pool.stats) if pool is not None else {}
                row = {"case": case["name"], "source": case["source"], "id": case["id"],
                       "prompt_ids_sha256": case["prompt_ids_sha256"], "repeat": repeat,
                       "step_ms": times, "decode_wall_ms": (end - start) * 1000,
                       "end_prefetch_drain_ms": (drained - end) * 1000,
                       "tpot_ms": (end - start) * 1000 / len(times),
                       "emitted_tokens": len(generated), "decode_calls": len(times), "output_ids": generated,
                        "sequence_match": generated == case["expected"], "memory": monitor.sample(),
                        "cache_reset_ms": reset_ms, "vm_before": vm_before, "vm_after": vm_after,
                        "resident_prime_enabled": args.prime_resident, "resident_prime_ms": prime_ms,
                        "vm_delta": {k: vm_after[k] - vm_before[k] for k in vm_before if k != "page_bytes"},
                       "mlx_active_bytes": mx.get_active_memory(), "mlx_peak_bytes": mx.get_peak_memory(),
                       "step_diagnostics": diagnostics,
                       "io_deltas": {k: stats.get(k, 0) - before.get(k, 0) for k in stats.keys() | before.keys()}}
                report["rows"].append(row)
                write_json(path, report)
                print(f"{args.strategy} {case['name']} repeat{repeat}: {row['tpot_ms']:.2f} ms/token", flush=True)
                del cache, logits
                gc.collect()
        # The only traced check is post-performance: first case, two decode calls.
        cache = restored_cache(first)
        if pool is not None:
            pool.initialize(manifest["ranking"])
        checks = mx.load(str(STATE / f"{first['name']}-checks.safetensors"))
        for trace in traces:
            trace.enabled = True
        token = first["pending"]
        for i in range(2):
            token, logits = step(model, cache, token, monitor)
            error = float(mx.max(mx.abs(logits.astype(mx.float32) - checks[f"logits{i}"].astype(mx.float32))).item())
            routes = [t._last_ids for t in traces]
            reference_routes = checks[f"routes{i}"].tolist()
            disagreements = sum(a != b for row, ref in zip(routes, reference_routes) for a, b in zip(row, ref))
            route_match = routes == reference_routes
            check = {"step": i, "token_match": token == first["expected"][i + 1],
                     "maxabs": error if math.isfinite(error) else None,
                     "route_match": route_match, "route_disagreements": disagreements}
            report["quick_correctness"].append(check)
            if not check["token_match"] or not route_match or not math.isfinite(error) or error > TOLERANCE:
                raise ValueError("Post-performance policy consistency check failed; timings rejected")
        if not all(row["sequence_match"] for row in report["rows"]):
            raise ValueError("Post-performance greedy sequence mismatch; timings rejected")
        drain(pool)
        monitor.check(sample=True)
        report.update(status="complete", summary=summary(report["rows"]))
    except Exception as exc:
        report.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
    except BaseException as exc:
        report.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            if pool is not None:
                pool.close()
        finally:
            if monitor is not None:
                ledger_entry("end_of_run", monitor, report["allocation"])
                report["memory"] = monitor.close()
                if report["memory"]["abort_reason"]:
                    report.update(status="rejected", error=report["memory"]["abort_reason"])
            write_json(path, report)
            print_ledger(report)
    return 0 if report["status"] == "complete" else 1


def summarize(args):
    subprocess.run([sys.executable, str(ROOT / "scripts/report_qwen_round.py"), "--write"], check=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--tokens", type=int, default=32, choices=range(3, 65), metavar="3..64")
    bench = commands.add_parser("run")
    bench.add_argument("--strategy", required=True, choices=CHOICES)
    bench.add_argument("--budget-gib", type=int, choices=(10, 14), required=True)
    bench.add_argument("--repeats", type=int, default=3, choices=range(1, 11), metavar="1..10")
    bench.add_argument("--repeat-start", type=int, default=0, choices=range(16), metavar="0..15",
                       help="Repetition index for a fresh-process balanced campaign")
    bench.add_argument("--run-id", default="")
    bench.add_argument("--wired-mode", choices=("resident", "unwired"), default="resident",
                       help="unwired reproduces the old residency bug for diagnostic A/B only")
    bench.add_argument("--safety-margin-mib", type=int, default=256, metavar="N",
                       help="Explicit process-level safety margin never allocated to the expert pool")
    bench.add_argument("--capacity-slots", type=int, default=None, metavar="N",
                       help="Override the computed expert-pool capacity (ladder runs)")
    bench.add_argument("--step-diagnostics", action="store_true",
                       help="Record per-step cache/I-O counters between timed steps; diagnostic runs only")
    bench.add_argument("--prime-resident", action=argparse.BooleanOptionalAction, default=True,
                       help="Read-only GPU cache preparation after CPU reset; setup time reported separately")
    bench.add_argument("--prefetch-depth", type=int, default=3, choices=range(0, 9), metavar="0..8",
                       help="Mutable-policy next-layer predicted experts and concurrent prefetch cap "
                            "(0 disables prediction; 3 reproduces the published campaign)")
    commands.add_parser("summarize")
    args = parser.parse_args()
    if args.command == "run" and args.run_id and not re.fullmatch(r"[A-Za-z0-9_]+", args.run_id):
        parser.error("--run-id must contain only letters, digits, or underscores")
    return {"prepare": prepare, "run": run, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
