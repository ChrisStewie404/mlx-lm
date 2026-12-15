"""CPU-only pack/cache tests. MLX is stubbed before importing the runtime.

No model, Metal device, or downloaded shards are needed. Real GPU numerical
equivalence and decode overlap measurements belong to the main harness.
"""

from concurrent.futures import Future
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import pack


def load_cpu_runtime():
    core = types.ModuleType("mlx.core")
    core.eval = Mock()
    core.async_eval = Mock()
    core.synchronize = Mock()
    nn = types.ModuleType("mlx.nn")
    nn.Module = object
    common = types.ModuleType("mlx_lm.layers.common")
    common.swiglu = Mock()
    mlx = types.ModuleType("mlx")
    mlx.core, mlx.nn = core, nn
    spec = importlib.util.spec_from_file_location("pmos_cpu_strategies", Path(__file__).with_name("strategies.py"))
    runtime = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": core, "mlx.nn": nn,
                                  "mlx_lm.layers.common": common}):
        spec.loader.exec_module(runtime)
    return runtime


strategies = load_cpu_runtime()


class HostSlab:
    def __init__(self, layout, slots):
        self.layout = layout
        self.parts = {p["name"]: bytearray(slots * p["nbytes"]) for p in layout.parts}

    def iovecs(self, slot):
        return [memoryview(self.parts[p["name"]])[slot * p["nbytes"]:(slot + 1) * p["nbytes"]]
                for p in self.layout.parts]


def make_source(root, dtype="BF16"):
    source = root / "source"
    source.mkdir()
    config = {"model_type": "qwen3_5_moe", "text_config": {
        "num_hidden_layers": 2, "num_experts": 16, "num_experts_per_tok": 8,
        "hidden_size": 64, "moe_intermediate_size": 64},
        "quantization": {"bits": 3, "group_size": 64, "mode": "affine",
                         "language_model.model.layers.0.mlp.gate": {"bits": 8, "group_size": 64}}}
    for name, value in (("config.json", config), ("tokenizer.json", {}), ("tokenizer_config.json", {})):
        (source / name).write_text(json.dumps(value))
    (source / "chat_template.jinja").write_text("{{ messages }}\n")
    banks, payloads = {}, {}
    for layer in range(2):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            for field in ("weight", "scales", "biases"):
                name = pack.expert_name(layer, f"{projection}.{field}")
                shape = [16, 64, 6 if field == "weight" else 1]
                kind = "U32" if field == "weight" else dtype
                size = 64 * shape[-1] * pack.DTYPE_BYTES[kind]
                banks[name] = {"shape": shape, "dtype": kind}
                payloads[name] = b"".join(bytes([layer * 16 + expert + 1]) * size for expert in range(16))
    for name in ("language_model.model.layers.0.mlp.gate.weight",
                 "language_model.model.layers.0.mlp.shared_expert_gate.weight",
                 "language_model.model.layers.0.mlp.shared_expert.up_proj.weight",
                 "language_model.model.layers.0.linear_attn.A_log"):
        banks[name] = {"shape": [64], "dtype": "U32"}
        payloads[name] = bytes(range(256))
    weight_map = {}
    for shard in range(2):
        filename = f"model-{shard + 1:05d}-of-00002.safetensors"
        header, chunks, offset = {"__metadata__": {"format": "mlx"}}, [], 0
        for name in list(banks)[shard::2]:
            data = payloads[name]
            header[name] = {**banks[name], "data_offsets": [offset, offset + len(data)]}
            offset += len(data)
            chunks.append(data)
            weight_map[name] = filename
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (source / filename).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(chunks))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    refresh_manifest(source)
    return source, payloads


def refresh_manifest(source):
    manifest = {"repo_id": pack.REPO, "revision": pack.REVISION,
                "files": [pack.file_info(p) for p in sorted(source.iterdir()) if p.name != "manifest.json"]}
    (source / "manifest.json").write_text(json.dumps(manifest))


class PackTests(unittest.TestCase):
    def test_lossless_stacked_shards_both_scale_dtypes(self):
        for dtype, scale in (("BF16", "bfloat16"), ("F16", "float16")):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source, payloads = make_source(root, dtype)
                before = {p.name: pack.file_info(p) for p in source.iterdir()}
                output = root / "packed"
                with redirect_stdout(io.StringIO()):
                    pack.pack(source, output)
                    pack.pack(source, output)
                meta = json.loads((output / "layout.json").read_text())
                layout = strategies.ExpertLayout(meta)
                self.assertEqual(layout.scale_dtype, scale)
                self.assertGreater(layout.stride, layout.payload_nbytes)
                for layer in range(2):
                    data = (output / "experts" / f"L{layer:02d}.bin").read_bytes()
                    for expert in range(16):
                        for part in meta["parts"]:
                            start = expert * meta["stride"] + part["offset"]
                            original = payloads[pack.expert_name(layer, part["source_suffix"])]
                            begin = expert * part["nbytes"]
                            self.assertEqual(data[start:start + part["nbytes"]], original[begin:begin + part["nbytes"]])
                        start = expert * meta["stride"] + meta["payload_nbytes"]
                        self.assertEqual(data[start:(expert + 1) * meta["stride"]], bytes(meta["stride"] - meta["payload_nbytes"]))
                with (output / "model.safetensors").open("rb") as stream:
                    header, _, base = pack.read_header(stream)
                    self.assertEqual(set(header), {n for n in payloads if ".switch_mlp." not in n})
                    for name, tensor in header.items():
                        stream.seek(base + tensor["data_offsets"][0])
                        self.assertEqual(stream.read(len(payloads[name])), payloads[name])
                for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                    self.assertEqual((source / name).read_bytes(), (output / name).read_bytes())
                self.assertEqual(before, {p.name: pack.file_info(p) for p in source.iterdir()})
                manifest = json.loads((output / "manifest.json").read_text())
                for info in manifest["files"]:
                    self.assertEqual(info, pack.file_info(output / info["path"], info["path"]))
                manifest["format_version"] = 1
                (output / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "Stale"):
                    pack.pack(source, output)

    def test_missing_or_incomplete_shards_never_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = make_source(root)
            shard = source / "model-00001-of-00002.safetensors"
            data = shard.read_bytes()
            shard.unlink()
            with self.assertRaisesRegex(ValueError, "Missing shards"):
                pack.pack(source, root / "packed")
            shard.write_bytes(data[:-1])
            refresh_manifest(source)
            with self.assertRaisesRegex(ValueError, "Incomplete safetensors"):
                pack.pack(source, root / "packed")
            self.assertFalse((root / "packed").exists())
            self.assertFalse(list(root.glob(".packed.packing-*")))

    def test_corrupt_output_and_layout_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, _ = make_source(root)
            output = root / "packed"
            with redirect_stdout(io.StringIO()):
                pack.pack(source, output)
            layout = json.loads((output / "layout.json").read_text())
            layout["parts"][1]["offset"] += 2
            with self.assertRaisesRegex(ValueError, "byte offsets"):
                strategies.ExpertLayout(layout)
            with (output / "experts/L00.bin").open("r+b") as stream:
                stream.write(b"bad")
            with self.assertRaisesRegex(ValueError, "Damaged output"):
                pack.pack(source, output)


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        source, _ = make_source(root)
        cls.packed = root / "packed"
        with redirect_stdout(io.StringIO()):
            pack.pack(source, cls.packed)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def pool(self, strategy, capacity=8):
        with patch.object(strategies, "Slab", HostSlab):
            pool = strategies.ExpertPool(self.packed, capacity * 16384 / 1024**2, strategy)
        self.addCleanup(pool.close)
        return pool

    def demand(self, pool, layer, ids):
        result = pool.demand(layer, ids)
        pool.wait(layer, ids, result[3])
        for expert, slot in zip(ids, result[2]):
            self.assertEqual(pool.slab.iovecs(slot)[0][0], layer * 16 + expert + 1)
        return result

    def test_fixed_does_not_admit_and_reads_past_padding(self):
        for strategy in strategies.STRATEGIES[:2]:
            pool = self.pool(strategy)
            pool.initialize([(0, e) for e in range(8)])
            original = dict(pool.entries)
            hits, misses, slots, _, _ = self.demand(pool, 1, list(range(8)))
            self.assertEqual(hits, [])
            self.assertEqual(misses, list(range(8)))
            self.assertTrue(all(s >= pool.capacity for s in slots))
            self.assertEqual(dict(pool.entries), original)
            pool.prefetch(1, [9, 10, 11], set())
            self.assertEqual(pool.stats["prefetch_reads"], 0)

    def test_global_lru_protects_hits_and_reset_restores_ranking(self):
        pool = self.pool(strategies.STRATEGIES[2])
        ranking = [(0, e) for e in range(8)]
        pool.initialize(ranking)
        self.demand(pool, 0, [0, 1, 2, 3, 8, 9, 10, 11])
        self.assertTrue(all((0, e) in pool.entries for e in range(4)))
        self.assertTrue(all((0, e) not in pool.entries for e in range(4, 8)))
        self.demand(pool, 1, list(range(8)))
        self.assertEqual(set(pool.entries), {(1, e) for e in range(8)})
        pool.reset_after_prefill()
        self.assertEqual(list(pool.entries), ranking)
        self.assertEqual(dict(pool.stats), {})

    def test_capacity_clamp_and_zero_budget_scratch(self):
        pool = self.pool(strategies.STRATEGIES[2], 100000)
        self.assertEqual(pool.capacity, 32)
        self.assertEqual(pool.allocated_bytes, 40 * pool.layout.payload_nbytes)
        empty = self.pool(strategies.STRATEGIES[2], 0)
        self.demand(empty, 1, list(range(8)))
        self.assertFalse(empty.entries)
        with self.assertRaises(ValueError):
            empty.demand(0, [0] * 8)

    def test_short_scatter_reads(self):
        pool = self.pool(strategies.STRATEGIES[0])

        def short_read(fd, bufs, offset):
            data = os.pread(fd, min(sum(map(len, bufs)), 1703), offset)
            remaining = memoryview(data)
            for buf in bufs:
                n = min(len(buf), len(remaining))
                buf[:n] = remaining[:n]
                remaining = remaining[n:]
            return len(data)

        with patch.object(strategies.os, "preadv", short_read, create=True):
            self.demand(pool, 1, [0, 7, 15])
        for expert, slot in zip([0, 7, 15], [8, 9, 10]):
            for buf in pool.slab.iovecs(slot):
                self.assertEqual(bytes(buf), bytes([16 + expert + 1]) * len(buf))

    def test_prefetch_bound_and_inflight_write_protection(self):
        pool = self.pool(strategies.STRATEGIES[2], 12)
        pool.initialize([(0, e) for e in range(12)])
        protected = {(0, e) for e in range(8)}
        futures = []

        def submit(*args, **kwargs):
            future = Future()
            futures.append(future)
            return future

        try:
            with patch.object(pool, "_submit", side_effect=submit):
                pool.prefetch(1, [0, 1, 2, 3], protected)
                pool.prefetch(1, [4, 5, 6], protected)
                self.assertEqual(len(futures), 3)
                self.assertTrue(protected <= pool.entries.keys())
                writing_slots = {pool.entries[(1, e)] for e in range(3)}
                self.assertNotIn(pool._slot(protected), writing_slots)
                self.assertIsNone(pool._slot(protected))
        finally:
            for future in futures:
                future.set_result(None)

    def test_runtime_shape_and_prefill_route_order_cpu_mock(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy needed only for CPU shape/order test")

        class Array(np.ndarray):
            @property
            def at(self):
                array = self

                class At:
                    def __getitem__(self, indices):
                        self.indices = indices
                        return self

                    def add(self, values):
                        result = array.copy()
                        np.add.at(result, self.indices, values)
                        return result

                return At()

        core = strategies.mx
        with patch.multiple(core, array=np.array, uint32=np.uint32, concatenate=np.concatenate,
                            zeros=lambda shape, dtype: np.zeros(shape, dtype=dtype).view(Array), create=True):
            for strategy in strategies.STRATEGIES:
                pool = self.pool(strategy)
                pool.initialize([(0, e) for e in range(8)])
                switch = strategies.OffloadedSwitch(pool, 0)

                def compute(x, slots, paired=False):
                    values = np.array([pool.slab.iovecs(s)[0][0] for s in slots])
                    if paired:
                        return x + values[:, None]
                    return x[:, None, :] + values[None, :, None]

                switch._compute = compute
                for batch, seq in ((1, 1), (1, 3), (2, 2)):
                    x = np.arange(batch * seq * 64, dtype=np.float32).reshape(batch, seq, 64)
                    routes = (np.arange(batch * seq * 8).reshape(batch, seq, 8) * 3) % 16
                    y = switch(x, routes)
                    self.assertEqual(y.shape, (*routes.shape, 64))
                    np.testing.assert_array_equal(y, x[..., None, :] + routes[..., None] + 1)
                pool.reset_after_prefill()
                self.assertEqual(list(pool.entries), [(0, e) for e in range(8)])


if __name__ == "__main__":
    unittest.main()
