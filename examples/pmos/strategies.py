"""Exact-routing Qwen experts with a bounded pool and three PMOS policies.

Only routed experts live here. The harness owns model loading, resident shared
experts, recurrent state, and total-process budgeting. Call initialize(ranking)
or reset_after_prefill() between prefill and measured decode.
"""

import ctypes
import fcntl
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.common import swiglu

STRATEGIES = ("Fixed-Wait-then-GPU", "Fixed-Ready-first", "Mutable-cross-layer-Ready-first")


class ExpertLayout:
    def __init__(self, meta):
        if (meta.get("format_version") != 2 or meta.get("byte_order") != "little"
                or sys.byteorder != "little" or meta.get("quantization_mode") != "affine"):
            raise ValueError("Unsupported or stale expert layout")
        for name in ("layers", "experts", "top_k", "hidden_size", "intermediate_size",
                     "bits", "group_size", "stride", "payload_nbytes", "alignment"):
            value = meta[name]
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid layout {name}")
            setattr(self, name, value)
        if (self.bits != 3 or self.group_size != 64 or self.top_k > self.experts
                or self.alignment != 16384 or self.stride % self.alignment
                or self.stride != math.ceil(self.payload_nbytes / self.alignment) * self.alignment):
            raise ValueError("Unsupported expert geometry")
        self.scale_dtype = meta["scale_dtype"]
        dtype = {"bfloat16": "BF16", "float16": "F16"}.get(self.scale_dtype)
        if dtype is None:
            raise ValueError("Expected BF16 or FP16 expert scales")
        self.parts = meta["parts"]
        expected = []
        offset = 0
        for name, rows, cols in (("w1", self.intermediate_size, self.hidden_size),
                                 ("w3", self.intermediate_size, self.hidden_size),
                                 ("w2", self.hidden_size, self.intermediate_size)):
            if cols % self.group_size:
                raise ValueError("Expert dimension is not group aligned")
            for suffix in ("q", "s", "b"):
                shape = [rows, cols * self.bits // 32 if suffix == "q" else cols // self.group_size]
                nbytes = math.prod(shape) * (4 if suffix == "q" else 2)
                expected.append({"name": f"{name}.{suffix}", "shape": shape,
                                 "dtype": "U32" if suffix == "q" else dtype,
                                 "offset": offset, "nbytes": nbytes})
                offset += nbytes
        if (len(self.parts) != len(expected) or offset != self.payload_nbytes
                or any(any(part.get(k) != v for k, v in spec.items())
                       for part, spec in zip(self.parts, expected))):
            raise ValueError("Invalid expert part shape, dtype, or byte offsets")
        self.nbytes = self.payload_nbytes
        self.dim, self.inter = self.hidden_size, self.intermediate_size


class Slab:
    """Own MLX storage; writable host aliases are valid until the slab is freed.

    Callers must finish GPU readers before reusing a slot. Integer storage keeps
    BF16/FP16 bits intact; view() changes only the dtype, not the data.
    """

    def __init__(self, layout, slots):
        import numpy as np

        self.layout = layout
        self.storage, self.parts, self.host = {}, {}, {}
        self._exports = []
        for part in layout.parts:
            name = part["name"]
            raw = mx.zeros((slots, *part["shape"]),
                           dtype=mx.uint32 if part["dtype"] == "U32" else mx.uint16)
            mx.eval(raw)
            # copy=False must fail rather than silently allocate a staging copy.
            exported = np.array(raw, copy=False)
            if not exported.flags.c_contiguous or exported.nbytes != slots * part["nbytes"]:
                raise ValueError("MLX did not export contiguous expert storage")
            address = exported.__array_interface__["data"][0]
            writable = (ctypes.c_ubyte * exported.nbytes).from_address(address)
            self.host[name] = memoryview(writable).cast("B")
            self._exports.append((exported, writable))
            self.storage[name] = raw
            self.parts[name] = raw if part["dtype"] == "U32" else raw.view(
                mx.bfloat16 if part["dtype"] == "BF16" else mx.float16)
        mx.eval(list(self.parts.values()))

    def iovecs(self, slot):
        return [self.host[p["name"]][slot * p["nbytes"]:(slot + 1) * p["nbytes"]]
                for p in self.layout.parts]

    def proj(self, name):
        return (*(self.parts[f"{name}.{s}"] for s in ("q", "s", "b")), self.layout.bits)

    def prime(self):
        """Touch every allocated cache page on GPU without changing its bytes."""
        mx.eval([mx.sum(array) for array in self.storage.values()])
        mx.synchronize()


class ExpertPool:
    def __init__(self, root, budget_mib, strategy, threads=8, trace=False, prefetch_depth=3):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        if not math.isfinite(budget_mib) or budget_mib < 0 or threads < 1:
            raise ValueError("Invalid expert-pool budget or I/O thread count")
        if not isinstance(prefetch_depth, int) or not 0 <= prefetch_depth <= 16:
            raise ValueError("Invalid next-layer prefetch depth")
        self.root = Path(root)
        self.strategy = strategy
        self.mutable = strategy == STRATEGIES[2]
        # Predicted next-layer experts requested per layer, and the concurrent
        # prefetch read cap. 3 reproduces the published campaign.
        self.prefetch_depth = prefetch_depth
        manifest = json.loads((self.root / "manifest.json").read_text())
        raw_layout = (self.root / "layout.json").read_bytes()
        recorded = [f for f in manifest.get("files", []) if f["path"] == "layout.json"]
        if (manifest.get("complete") is not True or manifest.get("format_version") != 2
                or len(recorded) != 1 or recorded[0]["bytes"] != len(raw_layout)
                or recorded[0]["sha256"] != hashlib.sha256(raw_layout).hexdigest()):
            raise ValueError("Incomplete pack or unverified/stale layout")
        self.layout = ExpertLayout(json.loads(raw_layout))
        # The caller budgets resident model/state separately. Scratch is additional
        # to this persistent-slot allowance and is reported in allocated_bytes.
        self.capacity = min(int(budget_mib * 1024**2) // self.layout.stride,
                            self.layout.layers * self.layout.experts)
        self.fds = []
        try:
            for layer in range(self.layout.layers):
                fd = os.open(self.root / "experts" / f"L{layer:02d}.bin", os.O_RDONLY)
                self.fds.append(fd)
                if os.fstat(fd).st_size != self.layout.experts * self.layout.stride:
                    raise ValueError(f"Incomplete expert layer: {layer}")
                if sys.platform == "darwin":
                    fcntl.fcntl(fd, 48, 1)  # F_NOCACHE, not a physical-I/O counter.
            self.slab = Slab(self.layout, self.capacity + self.layout.top_k)
        except BaseException:
            for fd in self.fds:
                os.close(fd)
            raise
        self.io = ThreadPoolExecutor(threads, thread_name_prefix="pmos-io")
        self.entries = OrderedDict()
        self.pending = {}
        self.prefetched = set()
        # One queued, unmaterialized next-layer prediction: (target layer, ids array).
        # Materializing it costs a host sync, so it is carried to the following
        # layer and read there, where a sync is already required.
        self.prediction = None
        self.free = list(range(self.capacity - 1, -1, -1))
        self._scratch_pending = {}
        self._ranking = []
        self.stats = Counter()
        self.trace = [] if trace else None

    @property
    def allocated_bytes(self):
        return (self.capacity + self.layout.top_k) * self.layout.payload_nbytes

    def _read(self, key, slot):
        start = time.perf_counter()
        bufs = self.slab.iovecs(slot)
        offset = key[1] * self.layout.stride
        # Parts are contiguous in each record. Read only payload, skip tail padding.
        while bufs:
            if hasattr(os, "preadv"):
                n = os.preadv(self.fds[key[0]], bufs, offset)
            else:
                data = os.pread(self.fds[key[0]], len(bufs[0]), offset)
                n = len(data)
                bufs[0][:n] = data
            if n <= 0:
                raise IOError(f"Short expert read: {key}")
            offset += n
            while bufs and n >= len(bufs[0]):
                n -= len(bufs.pop(0))
            if bufs and n:
                bufs[0] = bufs[0][n:]
        if self.trace is not None:
            self.trace.append({"event": "read", "key": key, "start": start,
                               "end": time.perf_counter()})

    def _submit(self, key, slot, prefetch=False):
        self.stats["prefetch_bytes" if prefetch else "demand_bytes"] += self.layout.nbytes
        self.stats["prefetch_reads" if prefetch else "demand_reads"] += 1
        return self.io.submit(self._read, key, slot)

    def _slot(self, protected):
        if self.free:
            return self.free.pop()
        for key, slot in self.entries.items():
            future = self.pending.get(key)
            if key not in protected and (future is None or future.done()):
                if future is not None:
                    future.result()
                del self.entries[key]
                self.pending.pop(key, None)
                if key in self.prefetched:
                    self.stats["prefetch_wasted"] += 1
                    self.prefetched.remove(key)
                self.stats["evictions"] += 1
                return slot
        return None

    def _keys(self, layer, ids):
        keys = [(layer, int(e)) for e in ids]
        if (not 0 <= layer < self.layout.layers or len(keys) > self.layout.top_k
                or len(set(keys)) != len(keys)
                or any(not 0 <= e < self.layout.experts for _, e in keys)):
            raise ValueError("Demand must contain at most top_k distinct valid experts")
        return keys

    def initialize(self, ranking):
        ranking = list(dict.fromkeys(tuple(pair) for pair in ranking))[:self.capacity]
        for layer, expert in ranking:
            self._keys(layer, [expert])
        self.drain()
        mx.synchronize()
        self.entries.clear()
        self.pending.clear()
        self.prefetched.clear()
        self.prediction = None
        self._scratch_pending.clear()
        self.free = list(range(self.capacity - 1, -1, -1))
        self._ranking = ranking
        # Keep even warm-start reads bounded, rather than queueing capacity tasks.
        for start in range(0, len(ranking), self.layout.top_k):
            for key in ranking[start:start + self.layout.top_k]:
                slot = self.free.pop()
                self.entries[key] = slot
                self.pending[key] = self._submit(key, slot)
            self.drain()
            self.pending.clear()
        self.stats.clear()
        if self.trace is not None:
            self.trace.clear()

    def reset_after_prefill(self):
        """Restore the initial ranking and clear prefill counters before decode."""
        self.initialize(self._ranking)

    def demand(self, layer, ids):
        """Caller must finish prior GPU readers before calling this method."""
        keys = self._keys(layer, ids)
        protected = set(keys)
        hits, misses, slots, futures = [], [], [], []
        for rank, key in enumerate(keys):
            future = self.pending.get(key)
            if key in self.entries:
                slot = self.entries[key]
                ready = future is None or future.done()
                if ready and future is not None:
                    future.result()
                (hits if ready else misses).append(rank)
                self.stats["hits" if ready else "misses"] += 1
                if key in self.prefetched:
                    self.stats["prefetch_used" if ready else "prefetch_late"] += 1
                    self.prefetched.remove(key)
            else:
                misses.append(rank)
                self.stats["misses"] += 1
                slot = self._slot(protected) if self.mutable else None
                if slot is not None:
                    self.entries[key] = slot
                else:
                    slot = self.capacity + rank
                    previous = self._scratch_pending.get(slot)
                    if previous is not None:
                        previous.result()
                future = self._submit(key, slot)
                self.pending[key] = future
                if slot >= self.capacity:
                    self._scratch_pending[slot] = future
            if self.mutable and key in self.entries:
                self.entries.move_to_end(key)
            slots.append(slot)
            if future is not None:
                futures.append(future)
        return hits, misses, slots, futures, protected

    def wait(self, layer, ids, futures):
        start = time.perf_counter()
        for future in futures:
            future.result()
        self.stats["io_wait_s"] += time.perf_counter() - start
        for expert in ids:
            self.pending.pop((layer, expert), None)
        # A resident slot whose read finished needs no further tracking: demand()
        # and _slot() both treat "no pending future" as ready. Prefetched keys that
        # are never demanded would otherwise accumulate for the whole request and
        # make the per-layer prefetch scan grow without bound.
        if len(self.pending) > self.layout.top_k:
            for key in [k for k, f in self.pending.items() if f.done()]:
                del self.pending[key]

    def queue_prediction(self, layer, ids):
        """Hand over a prediction for `layer` that is queued on GPU but not yet read.

        The array is never materialized here: `.tolist()` would block the host until
        the GPU drained, at the tail of the current layer, which is exactly the
        overlap this deferral exists to protect.
        """
        if not self.mutable or not self.prefetch_depth:
            return
        self.prediction = (layer, ids)

    def take_prediction(self):
        """Read the prediction queued one layer ago; returns (layer, ids) or None.

        Call this only after the caller's own `mx.eval`. The array was enqueued
        before this layer's input existed, so that evaluation has already completed
        it and the copy adds no further wait.
        """
        pending = self.prediction
        if pending is None:
            return None
        self.prediction = None
        layer, ids = pending
        return layer, ids.tolist()

    def prefetch(self, layer, ids, protected):
        depth = self.prefetch_depth
        if not self.mutable or not depth or not 0 <= layer < self.layout.layers:
            return
        protected = set(protected)
        available = max(0, depth - sum(not f.done() for f in self.pending.values()))
        for _, expert in self._keys(layer, list(dict.fromkeys(ids))[:min(depth, self.layout.top_k)]):
            if not available:
                break
            key = (layer, expert)
            if key in self.entries:
                continue
            slot = self._slot(protected)
            if slot is None:
                self.stats["prefetch_skipped"] += 1
                break
            self.entries[key] = slot
            self.entries.move_to_end(key, last=False)
            self.prefetched.add(key)
            protected.add(key)
            self.pending[key] = self._submit(key, slot, prefetch=True)
            available -= 1

    def drain(self):
        for future in list(self.pending.values()) + list(self._scratch_pending.values()):
            future.result()

    def close(self):
        self.io.shutdown(wait=True)
        mx.synchronize()
        for fd in self.fds:
            os.close(fd)
        self.fds.clear()


class OffloadedSwitch(nn.Module):
    """SwitchGLU replacement: x[..., D], indices[..., K] -> unweighted [..., K, D]."""

    def __init__(self, pool, layer):
        super().__init__()
        self._pool, self._layer = pool, layer
        # The harness binds layer+2's *quantized* router, not a float copy. Predicting
        # two layers ahead lets the prediction be read at the next layer's existing
        # host sync and still be issued before its target layer runs.
        self._skip_gate = None

    def _compute(self, x, slots, paired=False):
        rhs = mx.array(slots if paired else [slots], dtype=mx.uint32)
        x = x[:, None, :] if paired else mx.expand_dims(x, (-2, -3))

        def mm(value, name):
            q, s, b, bits = self._pool.slab.proj(name)
            return mx.gather_qmm(value, q, s, b, rhs_indices=rhs,
                                 transpose=True, group_size=self._pool.layout.group_size, bits=bits)

        up, gate = mm(x, "w3"), mm(x, "w1")
        return mm(swiglu(gate, up), "w2").squeeze(-2)

    def _prefill(self, x, routes):
        pool, k = self._pool, self._pool.layout.top_k
        pairs = {}
        for token, ids in enumerate(routes):
            pool._keys(self._layer, ids)
            for route, expert in enumerate(ids):
                pairs.setdefault(expert, []).append(token * k + route)
        experts = list(pairs)
        result = mx.zeros((len(routes) * k, x.shape[-1]), dtype=x.dtype)
        for start in range(0, len(experts), k):
            ids = experts[start:start + k]
            _, _, slots, futures, _ = pool.demand(self._layer, ids)
            pool.wait(self._layer, ids, futures)
            positions, pair_slots = [], []
            for expert, slot in zip(ids, slots):
                positions.extend(pairs[expert])
                pair_slots.extend([slot] * len(pairs[expert]))
            # Bound activation temporaries as well as loaded expert weights.
            for begin in range(0, len(positions), 256):
                pos = mx.array(positions[begin:begin + 256], dtype=mx.uint32)
                y = self._compute(x[pos // k], pair_slots[begin:begin + 256], paired=True)
                mx.eval(y)  # Complete all readers before any slot can be overwritten.
                result = result.at[pos].add(y)
                mx.eval(result)
        return result.reshape(len(routes), k, x.shape[-1])

    def __call__(self, x, indices):
        pool, k = self._pool, self._pool.layout.top_k
        if (x.shape[:-1] != indices.shape[:-1] or indices.shape[-1] != k
                or x.shape[-1] != pool.layout.hidden_size):
            raise ValueError("Expected x[..., hidden_size] and indices[..., top_k]")
        output_shape = (*indices.shape, x.shape[-1])
        flat = x.reshape(-1, x.shape[-1])
        predicted = None
        if flat.shape[0] == 1 and pool.mutable and pool.prefetch_depth and self._skip_gate is not None:
            width = min(pool.prefetch_depth, pool.layout.top_k)
            predicted = mx.argsort(-self._skip_gate(x), axis=-1)[..., :width].reshape(-1)
        # Evaluating x also fences the preceding layer's slot reads, even if a
        # caller supplies routing indices that were evaluated independently.
        mx.eval(x, indices)
        routes = indices.reshape(-1, k).tolist()
        if flat.shape[0] != 1:
            return self._prefill(flat, routes).reshape(output_shape)
        # The prediction queued one layer ago is already computed, so reading it
        # here costs a copy rather than a stall. Its target is this layer's
        # successor, which has not run yet.
        ready = pool.take_prediction()
        ids = routes[0]
        hits, misses, slots, futures, protected = pool.demand(self._layer, ids)
        outputs, order = [], []
        if pool.strategy != STRATEGIES[0] and hits:
            y = self._compute(flat, [slots[i] for i in hits])
            mx.async_eval(y)
            outputs.append(y)
            order.extend(hits)
            if pool.trace is not None:
                pool.trace.append({"event": "resident_submit", "layer": self._layer,
                                    "time": time.perf_counter()})
        # Prediction is optional work. Submit it only after current demand I/O
        # and resident computation have started, never as their prerequisite,
        # and hand it on unread so no host sync lands on this layer's tail.
        if predicted is not None:
            mx.async_eval(predicted)
            pool.queue_prediction(self._layer + 2, predicted)
        # Issue the deferred reads only once this layer's demand reads have
        # landed, so prefetch never competes with the critical path for I/O
        # threads. The deferred prediction targets the next layer, so reads can
        # overlap the remaining expert work and the next attention/router work.
        pool.wait(self._layer, ids, futures)
        if ready is not None:
            pool.prefetch(ready[0], ready[1], protected)
        rest = list(range(k)) if pool.strategy == STRATEGIES[0] else misses
        if rest:
            outputs.append(self._compute(flat, [slots[i] for i in rest]))
            order.extend(rest)
        result = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
        if order != list(range(k)):
            result = result[:, mx.array([order.index(i) for i in range(k)])]
        return result.reshape(output_shape)


RuntimeOffloadedSwitch = OffloadedSwitch
