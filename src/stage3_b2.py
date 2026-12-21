"""Build B2: A's flat tool schemas plus C's 500 empty-call samples.

B2 is row-for-row aligned with C (same order, requests, and targets) so the
only difference is that tool definitions stay in A's original flattened
parameter format instead of B's rewritten ``type/properties/required`` schema.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from config import STAGE3_DATA, TRAIN_DIR
from stage3_data import emit, make_row, unpack


def read_records(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def build(train_dir, stage3_data, output_dir):
    initial = {}
    with (train_dir / "initial_train.jsonl").open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            initial[line_no] = json.loads(line)

    c_rows = read_records(stage3_data / "C.jsonl")
    c_sources = read_records(stage3_data / "C.sources.jsonl")
    if len(c_rows) != len(c_sources):
        raise ValueError("C.jsonl and C.sources.jsonl have different lengths")

    needed_lines = set()
    for origin in c_sources:
        if origin["category"] == "irrelevance":
            needed_lines.update(origin["decoys"].values())

    pool_tools = {}
    with (train_dir / "extension_pool.jsonl").open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if line_no not in needed_lines:
                continue
            _, tools, _, _ = unpack(json.loads(line))
            pool_tools[line_no] = {tool["name"]: tool for tool in tools}

    records = []
    for c_row, origin in zip(c_rows, c_sources):
        if origin["category"] == "irrelevance":
            system, converted_tools, query, target = unpack(c_row)
            names = [tool["name"] for tool in converted_tools]
            if names != list(origin["decoys"]):
                raise ValueError(f"Tool order mismatch at {origin}")
            tools = []
            for name, line_no in origin["decoys"].items():
                try:
                    tools.append(pool_tools[line_no][name])
                except KeyError as exc:
                    raise ValueError(
                        f"Missing flat tool {name!r} at extension_pool line {line_no}"
                    ) from exc
            row = make_row(system, tools, query, target)
        else:
            if origin["source"] != "initial_train":
                raise ValueError(f"Unexpected non-empty origin: {origin}")
            try:
                row = initial[origin["line"]]
            except KeyError as exc:
                raise ValueError(f"Missing initial_train line {origin['line']}") from exc
        records.append((row, origin))

    counts = Counter(origin["category"] for _, origin in records)
    sources = Counter(origin["source"] for _, origin in records)
    if len(records) != 2500 or counts.get("irrelevance") != 500 or sources.get("initial_train") != 2000:
        raise ValueError(f"Unexpected B2 composition: {len(records)} rows, {dict(sources)}, {dict(counts)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    emitted = emit(output_dir / "B2.jsonl", records)
    print(json.dumps({"examples": len(records), "sources": dict(sources), "categories": emitted}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--stage3-data", type=Path, default=STAGE3_DATA)
    parser.add_argument("--output", type=Path, default=STAGE3_DATA)
    args = parser.parse_args()
    build(args.train_dir, args.stage3_data, args.output)


if __name__ == "__main__":
    main()
