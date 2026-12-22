"""Verify all official BF16 tensors, including vision and input embeddings."""

import argparse
from collections import Counter
from io import BytesIO
import json
from math import prod
from pathlib import Path
import re

from codec import BLOCK_BYTES, group_count, pack, unpack


def verify_tensor(source, offset, size, blob):
    source.seek(offset)
    packed = pack(source, size, blob)
    source.seek(offset)
    checked = 0
    for raw in unpack(blob):
        if source.read(len(raw)) != raw:
            raise ValueError(f"byte mismatch in group at tensor byte {checked}")
        checked += len(raw)
    if checked != size:
        raise ValueError("decoded length mismatch")
    table = 8 * (1 + group_count(size))
    descriptors = 4 * (size // BLOCK_BYTES)
    return Counter(
        tensors=1,
        raw=size,
        header=table,
        descriptors=descriptors,
        payload=packed - table - descriptors,
        packed=packed,
    )


def scopes(name, size):
    yield "all", 1
    if not name.startswith("model.llm."):
        return
    yield "text", 1
    if name == "model.llm.embed.weight":
        return
    # refmath loop core. Report repeated reads separately from physical storage.
    match = re.search(r"\.layers\.(\d+)\.", name)
    visits = 3 if match and 6 <= int(match[1]) < 18 else 1
    yield "text_visits_excluding_embed", visits
    if size >= 1_000_000:
        yield "entropy_probe_scope", visits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, help="new directory for optional tensor blobs"
    )
    args = parser.parse_args()
    totals = {}
    if args.output:
        args.output.mkdir()
    with args.checkpoint.open("rb") as source:
        length = int.from_bytes(source.read(8), "little")
        header = json.loads(source.read(length))
        base = source.tell()
        for name, entry in header.items():
            if name == "__metadata__" or entry["dtype"] != "BF16":
                continue
            start, end = entry["data_offsets"]
            size = end - start
            if start < 0 or size != prod(entry["shape"]) * 2 or "/" in name:
                raise ValueError(f"invalid tensor {name}")
            with (
                (args.output / (name + ".ixb")).open("x+b")
                if args.output
                else BytesIO()
            ) as blob:
                record = verify_tensor(source, base + start, size, blob)
            for scope, repeats in scopes(name, size):
                total = totals.setdefault(scope, Counter())
                for key, value in record.items():
                    total[key] += repeats * value
    if not totals:
        raise ValueError("no BF16 tensors")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
