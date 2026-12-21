"""Build F from D and unused course training questions. No benchmark inputs."""
from collections import Counter
from itertools import zip_longest
import json
import random
import re
import tempfile
from pathlib import Path

from config import STAGE3_DATA, TRAIN_DIR
from stage3_data import (PAIRS, category, compact, convert_tool, emit, make_row,
                         unpack, valid_calls)

DATA = STAGE3_DATA


def key(query):
    return " ".join(query.casefold().split())


def build():
    rng = random.Random(42)
    train, validation = [], []
    used = set()
    schemas = {}
    with (DATA / "D.jsonl").open() as data, (DATA / "D.sources.jsonl").open() as sources:
        for line, source in zip_longest(data, sources):
            row = json.loads(line)
            system, tools, query, answer = unpack(row)
            used.add(key(query))
            for tool in tools:
                schemas.setdefault(tool["name"], tool)
            train.append((row, dict(json.loads(source), kind="D")))
    if len(train) != 20000 or len(used) != 20000:
        raise ValueError("Expected original D")
    for name in ("validation", "initial_train"):
        for line in (TRAIN_DIR / (name + ".jsonl")).open():
            used.add(key(unpack(json.loads(line))[2]))

    pool = []
    for index, line in enumerate((TRAIN_DIR / "extension_pool.jsonl").open(), 1):
        prompt, tools, query, answer = unpack(json.loads(line))
        calls = json.loads(answer)
        if key(query) in used or not 1 <= len(calls) <= 6 or prompt != system:
            continue
        tools = [convert_tool(t) for t in tools]
        if valid_calls(tools, calls) and len(compact(tools)) < 5500:
            pool.append((index, tools, query, calls))
    rng.shuffle(pool)

    def add(dest, index, tools, query, calls, kind, **meta):
        tools = list(tools)
        rng.shuffle(tools)
        origin = dict(source="extension_pool", line=index, kind=kind,
                      category=category(tools, calls), **meta)
        dest.append((make_row(system, tools, query, compact(calls)), origin))
        used.add(key(query))

    def select(count, condition):
        for record in pool:
            index, tools, query, calls = record
            if key(query) not in used and condition(tools, calls):
                yield record
                count -= 1
                if count == 0:
                    return
        raise ValueError(f"Short by {count} samples")

    for label, size in (("simple", 160), ("multiple", 80), ("parallel", 80),
                        ("parallel_multiple", 80)):
        for record in select(size, lambda t, c: category(t, c) == label):
            add(validation, *record, "holdout")

    # Use close but distinct operations, then the original pool's distractors.
    def negatives(dest, hard, distractors, paired):
        for kind, size in (("related", hard), ("distractor", distractors)):
            def eligible(tools, calls):
                if len(calls) != 1:
                    return False
                name = calls[0]["name"]
                if kind == "related":
                    return PAIRS.get(name) in schemas and name not in {
                        "investment_profit", "project_investment_growth", "cagr", "compound_interest"}
                return len(tools) > 1 and name not in ("search", "get", "lookup")

            for index, tools, query, calls in select(size, eligible):
                name = calls[0]["name"]
                correct = next(t for t in tools if t["name"] == name)
                if kind == "related":
                    decoys = [schemas[PAIRS[name]]]
                else:
                    candidates = [t for t in tools if t["name"] != name]
                    decoys = rng.sample(candidates, min(len(candidates), rng.choice([1, 1, 1, 2, 3])))
                add(dest, index, decoys, query, [], "negative", difficulty=kind, removed=name)
                if paired:
                    positive = [correct] if rng.random() < 0.5 else [correct, *decoys]
                    add(dest, index, positive, query, calls, "paired_positive")
                    paired -= 1

    negatives(validation, 30, 70, 0)
    negatives(train, 400, 1400, 1000)

    # Remove a required numeric value that appears exactly once in the request.
    missing = 200
    for index, tools, query, calls in pool:
        if key(query) in used or len(calls) != 1:
            continue
        call = calls[0]
        spec = next(t for t in tools if t["name"] == call["name"])
        required = spec["parameters"]["required"]
        if call["name"] not in {
            "calculate_calorie_intake", "assess_diabetes_risk", "future_investment_value",
            "predict_forest_area", "potential_energy", "final_velocity", "investment_profit",
            "density", "displacement", "project_investment_growth", "permutation_count",
            "convert_cooking_measurements", "binomial_probability", "is_power",
        } or len(required) < 2:
            continue
        for field in required:
            value = call["arguments"][field]
            if type(value) is not int or value < 10:
                continue
            pattern = rf"(?<![\w.,:/-]){value}(?!\w|[.,:/-]\d)"
            changed, hits = re.subn(pattern, rng.choice(["[unknown]", "[not supplied]", "___"]), query)
            if hits == 1 and key(changed) not in used:
                add(train, index, [spec], changed, [], "negative", difficulty="missing", field=field)
                used.add(key(query))
                missing -= 1
                break
        if not missing:
            break
    if missing:
        raise ValueError("Insufficient missing-argument examples")

    for low, high, size in [(4, 6, 600), (3, 3, 900)]:
        for record in select(size, lambda t, c: low <= len(c) <= high):
            add(train, *record, "parallel")

    def precise(tools, calls):
        if len(calls) != 1:
            return False
        args = calls[0]["arguments"]
        return len(args) >= 3 or any(isinstance(v, (float, list, bool, dict))
                                     or re.search(r"\d{2}[-/:]\d{2}", str(v)) for v in args.values())

    for record in select(1500, precise):
        add(train, *record, "parameters")

    stats = {}
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        folder = Path(temp)
        for name, records, size in [("F", train, 26000), ("F_validation", validation, 500)]:
            rng.shuffle(records)
            inputs = set()
            for row, origin in records:
                _, tools, query, answer = unpack(row)
                if not tools or not valid_calls(tools, json.loads(answer)):
                    raise ValueError(origin)
                inputs.add((key(query), compact(sorted(tools, key=lambda t: t["name"]))))
            if len(inputs) != size or len(records) != size:
                raise ValueError(f"{name}: {len(inputs)} unique / {len(records)}")
            stats[name] = dict(categories=emit(folder / (name + ".jsonl"), records),
                               sources=Counter(o["kind"] for _, o in records))
        (folder / "F_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        for path in sorted(folder.iterdir()):
            path.replace(DATA / path.name)
    print(stats)


if __name__ == "__main__":
    build()
