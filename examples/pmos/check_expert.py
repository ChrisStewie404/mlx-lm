"""Opt-in independent layer-0 expert smokecheck; no GPU work on import."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "models/Qwen3.6-35B-A3B-3bit-MLX"
PACKED = MODEL.with_name(MODEL.name + "-packed")
RESULTS = ROOT / "m5-16g-results/qwen3.6-35b-a3b-3bit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace existing expert-check.json")
    args = parser.parse_args()
    output = RESULTS / "expert-check.json"
    if output.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite {output}; use --force explicitly")
    if not RESULTS.is_dir():
        raise FileNotFoundError(RESULTS)

    config = json.loads((MODEL / "config.json").read_bytes())
    text, quant = config["text_config"], config["quantization"]
    geometry = {"num_hidden_layers": 40, "num_experts": 256,
                "num_experts_per_tok": 8, "hidden_size": 2048,
                "moe_intermediate_size": 512}
    if any(text[k] != v for k, v in geometry.items()) or sys.byteorder != "little":
        raise ValueError("Expected little-endian Qwen expert geometry")
    index_bytes = (MODEL / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index_bytes)["weight_map"]
    raw_weights, sources, headers = [], [], {}
    # Independent extraction: no pack.py, layout offsets, Slab, or packed bytes.
    for projection, rows, cols in (("gate_proj", 512, 2048), ("up_proj", 512, 2048),
                                   ("down_proj", 2048, 512)):
        prefix = f"language_model.model.layers.0.mlp.switch_mlp.{projection}"
        effective = {**quant, **quant.get(prefix, {})}
        if (effective["bits"], effective["group_size"], effective.get("mode", "affine")) != (3, 64, "affine"):
            raise ValueError(f"Unexpected quantization: {prefix}")
        for field in ("weight", "scales", "biases"):
            key = f"{prefix}.{field}"
            shard = weight_map[key]
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name: {shard}")
            path = MODEL / shard
            with path.open("rb") as stream:
                if shard not in headers:
                    length = struct.unpack("<Q", stream.read(8))[0]
                    if not 2 <= length <= min(16 * 1024**2, path.stat().st_size - 8):
                        raise ValueError(f"Invalid header size: {shard}")
                    headers[shard] = (json.loads(stream.read(length)), 8 + length)
                header, base = headers[shard]
                tensor = header[key]
                dtype, width = ("U32", 4) if field == "weight" else ("BF16", 2)
                shape = [256, rows, cols * 3 // 32 if field == "weight" else cols // 64]
                begin, end = tensor["data_offsets"]
                if (tensor["dtype"] != dtype or tensor["shape"] != shape
                        or begin < 0 or end - begin != math.prod(shape) * width
                        or base + end > path.stat().st_size):
                    raise ValueError(f"Invalid source tensor geometry/dtype/extent: {key}")
                nbytes = 8 * math.prod(shape[1:]) * width
                stream.seek(base + begin)
                raw = stream.read(nbytes)  # Only experts 0..7, never the full bank.
                if len(raw) != nbytes:
                    raise IOError(f"Short selected-expert read: {key}")
            raw_weights.append((f"{projection}.{field}", dtype, (8, *shape[1:]), raw))
            sources.append({"key": key, "shard": shard, "dtype": dtype, "shape": shape,
                            "selected_shape": [8, *shape[1:]], "file_offset": base + begin,
                            "bytes_read": nbytes, "sha256": hashlib.sha256(raw).hexdigest()})

    # All MLX imports/allocations are behind explicit main(), never import-time.
    upstream = ROOT / "mlx-lm-upstream"
    sys.path.insert(0, str(upstream))
    import numpy as np
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.layers import moe
    from strategies import ExpertPool, OffloadedSwitch, STRATEGIES

    if Path(moe.__file__).resolve() != (upstream / "mlx_lm/layers/moe.py").resolve():
        raise RuntimeError("Reference must come from the separate upstream checkout")
    mx.set_memory_limit(512 * 1024**2)
    mx.set_cache_limit(64 * 1024**2)
    reference = moe.SwitchGLU(2048, 512, num_experts=8, bias=False)
    nn.quantize(reference, bits=3, group_size=64)
    weights = []
    for name, dtype, shape, raw in raw_weights:
        host = np.frombuffer(raw, dtype="<u4" if dtype == "U32" else "<u2").reshape(shape)
        value = mx.array(host)
        weights.append((name, value if dtype == "U32" else value.view(mx.bfloat16)))
    reference.load_weights(weights, strict=True)
    mx.eval(reference.parameters())
    del raw_weights, weights, host, value, raw

    seed, rtol, atol = 20261215, 0.02, 0.02
    rng = np.random.default_rng(seed)
    inputs = []
    for tokens in (1, 3):
        x = mx.array(rng.standard_normal((1, tokens, 2048)).astype(np.float32)).astype(mx.bfloat16)
        # Interleaved hits/misses in decode; repeated experts in shuffled token order.
        routes = [[6, 0, 5, 2, 7, 1, 4, 3]]
        if tokens == 3:
            routes += [list(range(8)), rng.permutation(8).tolist()]
        indices = mx.array([routes], dtype=mx.uint32)
        expected = reference(x, indices)
        mx.eval(x, indices, expected)
        inputs.append((x, indices, np.array(expected.astype(mx.float32)),
                       np.array(expected.view(mx.uint16))))
    del expected

    cases = []
    for strategy in STRATEGIES:
        pool = ExpertPool(PACKED, 64, strategy)
        try:
            layout = pool.layout
            if (pool.capacity, layout.layers, layout.experts, layout.top_k,
                    layout.hidden_size, layout.intermediate_size, layout.scale_dtype) != (
                    48, 40, 256, 8, 2048, 512, "bfloat16"):
                raise ValueError("Unexpected packed expert geometry or pool capacity")
            switch = OffloadedSwitch(pool, 0)
            switch._next_gate = None
            for x, indices, expected, expected_bits in inputs:
                pool.initialize([(0, expert) for expert in range(4)])
                pool.slab.prime()
                actual = switch(x, indices)
                mx.eval(actual)
                shape_ok = tuple(actual.shape) == expected.shape == (*indices.shape, 2048)
                dtype_ok = actual.dtype == mx.bfloat16
                values = np.array(actual.astype(mx.float32))
                finite = bool(np.isfinite(values).all() and np.isfinite(expected).all())
                error = np.abs(values - expected) if shape_ok else None
                mask = np.abs(expected) > atol
                maxabs = float(error.max()) if shape_ok and finite else None
                maxrelative = (float((error[mask] / np.abs(expected[mask])).max())
                               if shape_ok and finite and mask.any() else None)
                close = bool(shape_ok and finite and np.allclose(values, expected, rtol=rtol, atol=atol))
                bit_equal = bool(shape_ok and dtype_ok and np.array_equal(
                    np.array(actual.view(mx.uint16)), expected_bits))
                hits, misses = pool.stats["hits"], pool.stats["misses"]
                coverage_ok = hits == misses == 4 and pool.stats["prefetch_reads"] == 0
                cases.append({"strategy": strategy, "layer": 0, "input_shape": list(x.shape),
                              "shape": list(actual.shape), "dtype": str(actual.dtype),
                              "indices": indices.tolist(), "hits": hits, "misses": misses,
                              "prefetch_reads": pool.stats["prefetch_reads"],
                              "maxabs": maxabs, "maxrelative": maxrelative,
                              "relative_elements": int(mask.sum()), "allclose": close,
                              "strict_bit_equal": bit_equal, "finite": finite,
                              "passed": close and dtype_ok and coverage_ok,
                              "input_sample16": np.array(x.astype(mx.float32)).reshape(-1)[:16].tolist()})
                del actual
        finally:
            pool.close()
        del switch, pool
        gc.collect()
        mx.clear_cache()

    passed = len(cases) == 6 and all(case["passed"] for case in cases)
    report = {"passed": passed, "checkpoint": str(MODEL), "packed": str(PACKED),
              "source_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
              "reference": str(Path(moe.__file__).resolve()),
              "reference_sha256": hashlib.sha256(Path(moe.__file__).read_bytes()).hexdigest(),
              "strategies_sha256": hashlib.sha256(Path(__file__).with_name("strategies.py").read_bytes()).hexdigest(),
              "geometry": geometry, "experts": list(range(8)), "layer": 0,
              "bits": 3, "group_size": 64, "pool_mib": 64, "pool_slots": 48,
              "scratch_slots": 8, "seed": seed, "input_rng": "numpy.default_rng/PCG64 standard_normal -> FP32 -> BF16",
              "rtol": rtol, "atol": atol, "relative_magnitude_gt": atol,
              "criterion": "all finite; abs(actual-reference) <= atol + rtol*abs(reference)",
              "upstream_forward_calls": 2, "offloaded_forward_calls": 6,
              "source_payload_bytes_read": sum(s["bytes_read"] for s in sources),
              "sources": sources, "cases": cases,
              "limitations": ["Independent unweighted expert-block check, not a full-model check or TPOT measurement.",
                              "Only layer 0 experts 0..7 and synthetic BF16 inputs; layer 39 is not tested.",
                              "No learned router, routing weights/reduction, shared experts, attention, or recurrent state.",
                              "No prefetch, eviction, or upstream >=64-route sorting coverage.",
                              "Independent upstream FFN and source bytes; both paths still use MLX kernels.",
                              "512 MiB MLX allocation limit is not a measured process-RSS cap."]}
    with output.open("w" if args.force else "x") as stream:
        stream.write(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    if not passed:
        raise AssertionError(f"Expert smokecheck failed; measured cases saved to {output}")
    print(output)


if __name__ == "__main__":
    main()
