"""Lossless, bounded-memory Qwen3.6 expert packing (standard library only)."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile


VERSION = 2
REVISION = "794408c4b69a90c9a7b96d3fce6949cccf08df85"
REPO = "andrevp/Qwen3.6-35B-A3B-3bit-MLX"
ALIGN = 16384
CHUNK = 1024 * 1024
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(data):
    return json.loads(data, object_pairs_hook=json_object)


def read_exact(stream, size):
    data = stream.read(size)
    require(len(data) == size, f"Short read: expected {size}, got {len(data)}")
    return data


def file_info(path, name=None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(CHUNK), b""):
            digest.update(data)
    return {"path": name or path.name, "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def sync_file(stream):
    stream.flush()
    os.fsync(stream.fileno())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    with path.open("xb") as stream:
        stream.write((json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
        sync_file(stream)


def read_header(stream):
    size = os.fstat(stream.fileno()).st_size
    length = struct.unpack("<Q", read_exact(stream, 8))[0]
    require(2 <= length <= min(100 * 1024 * 1024, size - 8),
            "Invalid or incomplete safetensors header")
    header = load_json(read_exact(stream, length))
    require(isinstance(header, dict), "Safetensors header must be an object")
    metadata = header.pop("__metadata__", {})
    require(isinstance(metadata, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
    ), "Invalid safetensors metadata")
    spans = []
    for name, tensor in header.items():
        dtype, shape = tensor.get("dtype"), tensor.get("shape")
        offsets = tensor.get("data_offsets")
        require(dtype in DTYPE_BYTES and isinstance(shape, list) and all(
            type(n) is int and n >= 0 for n in shape), f"Invalid tensor: {name}")
        require(isinstance(offsets, list) and len(offsets) == 2 and all(
            type(n) is int and n >= 0 for n in offsets), f"Invalid offsets: {name}")
        begin, stop = offsets
        require(stop - begin == math.prod(shape) * DTYPE_BYTES[dtype],
                f"Wrong tensor byte count: {name}")
        spans.append((begin, stop, name))
    end = 0
    for begin, stop, name in sorted(spans):
        require(begin == end, f"Gap or overlap before {name}")
        end = stop
    require(8 + length + end == size, "Incomplete safetensors data or trailing bytes")
    return header, metadata, 8 + length


def expert_name(layer, suffix):
    return f"language_model.model.layers.{layer}.mlp.switch_mlp.{suffix}"


def expert_layout(config, tensors):
    require(config.get("model_type") == "qwen3_5_moe", "Expected Qwen3.6 MoE config")
    text = config["text_config"]
    layout = {target: text[source] for target, source in (
        ("layers", "num_hidden_layers"), ("experts", "num_experts"),
        ("top_k", "num_experts_per_tok"), ("hidden_size", "hidden_size"),
        ("intermediate_size", "moe_intermediate_size"))}
    require(all(type(v) is int and v > 0 for v in layout.values())
            and layout["top_k"] <= layout["experts"], "Invalid model geometry")
    quant = config["quantization"]
    require(quant.get("bits") == 3 and quant.get("group_size") == 64
            and quant.get("mode", "affine") == "affine", "Expected affine 3-bit group-64")
    parts, names, offset, scale_dtype = [], set(), 0, None
    for target, projection, rows, cols in (
        ("w1", "gate_proj", layout["intermediate_size"], layout["hidden_size"]),
        ("w3", "up_proj", layout["intermediate_size"], layout["hidden_size"]),
        ("w2", "down_proj", layout["hidden_size"], layout["intermediate_size"]),
    ):
        require(cols % 64 == 0, "Expert input dimension must be group aligned")
        for suffix, field in (("q", "weight"), ("s", "scales"), ("b", "biases")):
            source_suffix = f"{projection}.{field}"
            tensor = tensors[expert_name(0, source_suffix)]
            dtype = tensor["dtype"]
            shape = [rows, cols * 3 // 32 if suffix == "q" else cols // 64]
            if suffix == "q":
                require(dtype == "U32", "Expected uint32 packed expert weights")
            else:
                require(dtype in ("BF16", "F16"), "Expected BF16 or FP16 scales/biases")
                scale_dtype = scale_dtype or dtype
                require(dtype == scale_dtype, "Mixed expert scale/bias dtypes are unsupported")
            for layer in range(layout["layers"]):
                name = expert_name(layer, source_suffix)
                actual = tensors[name]
                require(actual["dtype"] == dtype and actual["shape"] == [layout["experts"], *shape],
                        f"Expected stacked expert bank: {name}")
                override = quant.get(name.rsplit(".", 1)[0], {})
                require(override.get("bits", 3) == 3 and override.get("group_size", 64) == 64
                        and override.get("mode", "affine") == "affine",
                        f"Unsupported expert quantization override: {name}")
                names.add(name)
            nbytes = math.prod(shape) * DTYPE_BYTES[dtype]
            parts.append({"name": f"{target}.{suffix}", "source_suffix": source_suffix,
                          "shape": shape, "dtype": dtype, "offset": offset, "nbytes": nbytes})
            offset += nbytes
    require(names == {n for n in tensors if ".switch_mlp." in n}, "Unexpected routed tensor namespace")
    layout.update(format_version=VERSION, alignment=ALIGN, bits=3, group_size=64,
                  scale_dtype={"BF16": "bfloat16", "F16": "float16"}[scale_dtype],
                  parts=parts, payload_nbytes=offset, stride=(offset + ALIGN - 1) // ALIGN * ALIGN,
                  byte_order="little", quantization_mode="affine", resident_file="model.safetensors")
    return layout, names


def pack(source, output):
    source, output = source.resolve(), output.resolve()
    require(source != output and source not in output.parents and output not in source.parents,
            "Source and output must be separate directories")
    require(output.parent.is_dir(), f"Output parent does not exist: {output.parent}")
    index_bytes = (source / "model.safetensors.index.json").read_bytes()
    weight_map = load_json(index_bytes)["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    require(shard_names and all(Path(n).name == n and n.endswith(".safetensors") for n in shard_names),
            "Invalid shard names")
    missing = [n for n in shard_names if not (source / n).is_file()]
    require(not missing, f"Missing shards (download must finish first): {', '.join(missing)}")
    require((source / "manifest.json").is_file(), "Source verification manifest missing; download is incomplete")
    manifest_bytes = (source / "manifest.json").read_bytes()
    manifest = load_json(manifest_bytes)
    require(manifest.get("revision") == REVISION and manifest.get("repo_id") == REPO,
            "Source manifest is not the pinned Qwen3.6 checkpoint")
    source_files = {f["path"]: f for f in manifest["files"]}
    require(len(source_files) == len(manifest["files"]), "Duplicate source manifest paths")
    small_names = {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    small_names.update(p.name for p in source.iterdir() if p.is_file() and (
        p.name.startswith(("tokenizer", "special_tokens", "generation_config", "added_tokens", "chat_template"))
        and p.suffix in (".json", ".jinja", ".model")))
    small_files = {n: (source / n).read_bytes() for n in sorted(small_names)}
    for name, data in {**small_files, "model.safetensors.index.json": index_bytes}.items():
        require(source_files.get(name) == {"path": name, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest()}, f"Source metadata checksum mismatch: {name}")
    provenance = {"repo_id": REPO, "revision": REVISION,
                  "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
    if output.exists():
        require((output / "manifest.json").is_file(), "Incomplete output; move it aside before retrying")
        previous = load_json((output / "manifest.json").read_bytes())
        require(previous.get("complete") is True and previous.get("format_version") == VERSION
                and previous.get("source") == provenance, "Stale output format/source; move it aside")
        files = previous["files"]
        expected = {f"experts/L{i:02d}.bin" for i in range(load_json(small_files["config.json"])["text_config"]["num_hidden_layers"])}
        expected.update(small_names | {"model.safetensors", "layout.json"})
        require(len(files) == len(expected) and {f["path"] for f in files} == expected,
                "Incomplete output manifest")
        require({str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()}
                == expected | {"manifest.json"}, "Unexpected output files")
        for info in files:
            require(file_info(output / info["path"], info["path"]) == info,
                    f"Damaged output: {info['path']}")
        require(load_json((output / "layout.json").read_bytes())["format_version"] == VERSION,
                "Stale layout format")
        print(f"Verified existing pack: {output}", flush=True)
        return

    with ExitStack() as stack:
        streams, bases, tensors, stats = {}, {}, {}, {}
        for name in shard_names:
            stream = stack.enter_context((source / name).open("rb"))
            stats[name] = os.fstat(stream.fileno())
            header, _, base = read_header(stream)
            require(set(header) == {k for k, v in weight_map.items() if v == name},
                    f"Shard/index mismatch: {name}")
            require(file_info(source / name) == source_files.get(name), f"Shard checksum mismatch: {name}")
            streams[name], bases[name] = stream, base
            tensors.update(header)
        layout, routed = expert_layout(load_json(small_files["config.json"]), tensors)
        resident = {n: t for n, t in tensors.items() if n not in routed}
        require(resident, "No resident tensors")
        dense_header, offset = {"__metadata__": {"format": "mlx"}}, 0
        for name, tensor in resident.items():
            nbytes = tensor["data_offsets"][1] - tensor["data_offsets"][0]
            dense_header[name] = {**tensor, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        raw_header = json.dumps(dense_header, separators=(",", ":")).encode()
        raw_header += b" " * (-len(raw_header) % 8)

        def seek_tensor(name, extra=0):
            shard = weight_map[name]
            stream = streams[shard]
            stream.seek(bases[shard] + tensors[name]["data_offsets"][0] + extra)
            return stream

        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.packing-", dir=output.parent))
        try:
            (staging / "experts").mkdir()
            files = []
            for layer in range(layout["layers"]):
                relative = f"experts/L{layer:02d}.bin"
                digest = hashlib.sha256()
                with (staging / relative).open("xb") as dst:
                    for expert in range(layout["experts"]):
                        record = bytearray(layout["stride"])
                        for part in layout["parts"]:
                            src = seek_tensor(expert_name(layer, part["source_suffix"]), expert * part["nbytes"])
                            start = part["offset"]
                            record[start:start + part["nbytes"]] = read_exact(src, part["nbytes"])
                        dst.write(record)
                        digest.update(record)
                    sync_file(dst)
                info = file_info(staging / relative, relative)
                require(info["bytes"] == layout["experts"] * layout["stride"]
                        and info["sha256"] == digest.hexdigest(), f"Expert readback mismatch: {relative}")
                files.append(info)
                print(f"Verified {relative}: {layout['experts']} records", flush=True)

            digest = hashlib.sha256()
            with (staging / "model.safetensors").open("xb") as dst:
                data = struct.pack("<Q", len(raw_header)) + raw_header
                dst.write(data)
                digest.update(data)
                for name, tensor in resident.items():
                    src = seek_tensor(name)
                    remaining = tensor["data_offsets"][1] - tensor["data_offsets"][0]
                    while remaining:
                        data = read_exact(src, min(CHUNK, remaining))
                        dst.write(data)
                        digest.update(data)
                        remaining -= len(data)
                sync_file(dst)
            info = file_info(staging / "model.safetensors")
            require(info["sha256"] == digest.hexdigest(), "Resident tensor readback mismatch")
            files.append(info)
            for name, data in small_files.items():
                with (staging / name).open("xb") as dst:
                    dst.write(data)
                    sync_file(dst)
                info = file_info(staging / name)
                require(info == source_files[name], f"Metadata readback mismatch: {name}")
                files.append(info)
            write_json(staging / "layout.json", layout)
            require(load_json((staging / "layout.json").read_bytes()) == layout, "Layout readback mismatch")
            files.append(file_info(staging / "layout.json"))
            for name, before in stats.items():
                after = (source / name).stat()
                require(all(getattr(before, k) == getattr(after, k) for k in (
                    "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")), "Source changed during packing")
            require((source / "manifest.json").read_bytes() == manifest_bytes, "Source manifest changed")
            completed = {"format_version": VERSION, "complete": True, "source": provenance,
                         "scale_dtype": layout["scale_dtype"],
                         "verification": {"expert_records": layout["layers"] * layout["experts"],
                                          "expert_banks": len(routed), "resident_tensors": len(resident)},
                         "verification_method": "source SHA256 and byte-exact output SHA256 readback; no conversion",
                         "files": sorted(files, key=lambda f: f["path"])}
            sync_directory(staging / "experts")
            # The completion manifest is the last file; publish the directory atomically.
            write_json(staging / "manifest.json", completed)
            sync_directory(staging)
            require(not output.exists(), "Output appeared during packing; refusing to replace it")
            os.rename(staging, output)
            sync_directory(output.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    print(f"Packed and verified: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        pack(args.source, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"pack.py: {error}\n")


if __name__ == "__main__":
    main()
