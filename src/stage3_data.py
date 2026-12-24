"""Build the B/C/D training ablations exclusively from course training sources."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import tempfile

from config import STAGE3_DATA, TRAIN_DIR


# Each row pairs distinct operations on related inputs. The paired operation
# supplies a hard distractor. Medium examples use other operations in the domain.
DOMAINS = [
    [
        ("calculate_standard_deviation", "calculate_median"),
        ("std_deviation", "average"),
        ("mean_confidence_interval", "create_histogram"),
        ("independent_samples_t_test", "chi_square_independence_test"),
        ("linear_regression_prediction", "cosine_similarity"),
    ],
    [
        ("min_meeting_rooms", "can_attend_all_meetings"),
        ("is_leap_year", "get_holidays_by_year"),
        ("format_date", "is_hotel_available"),
        ("get_city_from_zipcode", "directions_between_2_locations"),
    ],
    [
        ("triangle_area", "circle_area"),
        ("polygon_area_shoelace", "euclidean_distance"),
        ("numerical_derivative", "integrate"),
        ("solve_quadratic", "calculate_angle"),
        ("least_common_multiple", "greatest_common_divisor"),
        ("is_perfect_square", "is_power_of_two"),
    ],
    [
        ("find_n_largest_numbers", "find_kth_smallest_number"),
        ("find_pairs_with_sum", "find_max_subarray_sum"),
        ("find_next_greater_element", "find_equilibrium_index"),
        ("find_duplicate_number", "find_missing_number"),
        ("find_majority_element", "find_minimum_rotated_sorted_array"),
        ("flatten_list", "merge_sorted_lists"),
    ],
    [
        ("is_valid_palindrome", "reverse_string"),
        ("find_longest_word", "find_first_non_repeating_char"),
        ("is_anagram_phrase", "is_rotation"),
        ("is_valid_ip_address", "get_ip_location"),
        ("is_valid_email", "generate_password"),
    ],
    [
        ("calculate_quarterly_dividend", "monthly_mortgage_payment"),
        ("cagr", "compound_interest"),
        ("calculate_investment_return", "california_alimony"),
        ("project_investment_growth", "investment_profit"),
    ],
]
PAIRS = {}
for domain in DOMAINS:
    for left, right in domain:
        PAIRS[left] = right
        PAIRS[right] = left

TYPES = {
    "str": "string", "int": "integer", "float": "float", "bool": "boolean",
    "list": "array", "tuple": "array", "set": "array", "dict": "dict",
    "string": "string", "integer": "integer", "boolean": "boolean",
    "array": "array", "number": "number", "object": "dict", "callable": "string",  # Course targets serialize expressions as text.
}
CHECKS = {
    "integer": lambda value: type(value) is int,
    "float": lambda value: type(value) in (int, float),
    "number": lambda value: type(value) in (int, float),
    "string": lambda value: isinstance(value, str),
    "boolean": lambda value: isinstance(value, bool),
    "array": lambda value: isinstance(value, list),
    "dict": lambda value: isinstance(value, dict),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def convert_type(raw):
    text = re.split(r",\s*(?:optional|required|mandatory|default)\b", raw.lower(), maxsplit=1)[0].strip()
    outer, _, inner = text.partition("[")
    if outer not in TYPES:
        raise ValueError(f"Unsupported parameter type: {raw!r}")
    result = {"type": TYPES[outer]}
    if result["type"] == "array" and inner:
        item = inner.removesuffix("]")
        if item == "union[int, float]":
            result["items"] = {"type": "number"}
        elif outer == "tuple" and len(set(item.split(", "))) == 1:
            result["items"] = convert_type(item.split(", ")[0])
        elif outer != "tuple":
            result["items"] = convert_type(item)
    return result


def is_nested(tool):
    params = tool["parameters"]
    return isinstance(params.get("properties"), dict) and isinstance(params.get("type"), str)


def infer_required(spec):
    """Infer unconditional presence from the definition alone, never a call label."""
    if isinstance(spec.get("required"), bool):
        return spec["required"]
    if isinstance(spec.get("optional"), bool):
        return not spec["optional"]

    # The type annotation is more specific than incidental words in prose.
    annotation = spec["type"].casefold()
    if re.search(r",\s*(?:required|mandatory)\b", annotation):
        return True
    if re.search(r",\s*(?:optional|default)\b", annotation):
        return False

    text = " ".join(spec.get("description", "").casefold().split())
    if re.search(r"\b(?:not optional|cannot be omitted|must be (?:provided|specified))\b"
                 r"|(?:^|[.(] *)(?:required|mandatory)(?:[.):]|$)", text):
        return True
    if re.search(r"\b(?:optional|not required|may be omitted|can be omitted)\b", text):
        return False
    if re.search(r"\b(?:no default|without a default|default is not provided)\b", text):
        return True
    if re.search(r"\bby default\b|\(default\)|\bdefaults? (?:to|is|of)\b"
                 r"|\bdefault(?: value)?\s*[:=]|\bdefault (?:[a-z]+ ){1,3}is\b"
                 r"|\bif (?:omitted|not (?:provided|specified|supplied|set))\b[^.]*\bdefault\b",
                 text):
        return False
    # xLAM also puts examples in 'default'. A bare value is not evidence of optionality.
    return True


def convert_tool(tool):
    if is_nested(tool):
        # Never infer required fields over an explicitly supplied schema.
        return tool
    properties = {}
    required = []
    for key, spec in tool["parameters"].items():
        raw = spec["type"]
        prop = {**spec, **convert_type(raw)}
        mandatory = infer_required(spec)
        if mandatory:
            required.append(key)
        if "default" in prop and (mandatory or not valid_value(prop["default"], prop)):
            del prop["default"]
        properties[key] = prop
    return {**tool, "parameters": {"type": "dict", "properties": properties, "required": required}}


def unpack(row):
    system, user, answer = row["messages"]
    tools_text, query = user["content"].removeprefix("Available tools:\n").split("\n\nUser request:\n", 1)
    return system["content"], json.loads(tools_text), query, answer["content"]


def make_row(system, tools, query, target):
    user = f"Available tools:\n{compact(tools)}\n\nUser request:\n{query}"
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": target},
    ]}


def valid_value(value, spec):
    check = CHECKS.get(spec["type"])
    if check is None or not check(value):
        return False
    if spec["type"] == "array" and "items" in spec:
        return all(valid_value(item, spec["items"]) for item in value)
    return True


def valid_calls(tools, calls):
    by_name = {tool["name"]: tool["parameters"] for tool in tools}
    if len(by_name) != len(tools):
        return False
    for call in calls:
        schema = by_name.get(call["name"])
        args = call["arguments"]
        if schema is None or not isinstance(args, dict) or set(schema["required"]) - args.keys():
            return False
        props = schema["properties"]
        if any(key not in props or not valid_value(value, props[key]) for key, value in args.items()):
            return False
    return True


def category(tools, calls):
    if not calls:
        return "irrelevance"
    if len(calls) == 1:
        return "simple" if len(tools) == 1 else "multiple"
    return "parallel" if len({call["name"] for call in calls}) == 1 else "parallel_multiple"


def read_rows(name):
    with (TRAIN_DIR / f"{name}.jsonl").open(encoding="utf-8") as source:
        return [unpack(json.loads(line)) for line in source]


def emit(path, records):
    counts = Counter()
    with path.open("w", encoding="utf-8") as data, path.with_suffix(".sources.jsonl").open(
        "w", encoding="utf-8"
    ) as provenance:
        for row, origin in records:
            data.write(compact(row) + "\n")
            provenance.write(compact(origin) + "\n")
            counts[origin["category"]] += 1
    return dict(counts)


def build(output, seed):
    rng = random.Random(seed)
    initial = read_rows("initial_train")
    pool = read_rows("extension_pool")
    validation = read_rows("validation")
    excluded = {query.strip().casefold() for _, _, query, _ in initial + validation}
    baseline = []
    conflicts = []
    for line, (system, tools, query, target) in enumerate(initial, 1):
        converted = [convert_tool(tool) for tool in tools]
        calls = json.loads(target)
        if not valid_calls(converted, calls):
            conflicts.append(line)
        origin = {"source": "initial_train", "line": line, "category": category(converted, calls)}
        baseline.append((make_row(system, converted, query, target), origin))

    # Collect candidate definitions from training data only.
    decoys = {}
    for line, (_, tools, _, _) in enumerate(pool, 1):
        for tool in tools:
            name = tool["name"]
            if name in PAIRS and name not in decoys:
                decoys[name] = (convert_tool(tool), line)
    domains = [{name for pair in domain for name in pair if name in decoys} for domain in DOMAINS]
    domain_of = {name: group for group in domains for name in group}
    indices = list(range(len(pool)))
    rng.shuffle(indices)
    negatives = {"hard": [], "medium": [], "easy": []}
    targets = {"hard": 800, "medium": 1600, "easy": 1600}
    for index in indices:
        system, _, query, target = pool[index]
        key = query.strip().casefold()
        if key in excluded:
            continue
        calls = json.loads(target)
        if len(calls) != 1:
            continue
        name = calls[0]["name"]
        if name not in domain_of or PAIRS[name] not in decoys:
            continue
        difficulty = next((d for d, n in targets.items() if len(negatives[d]) < n), None)
        if difficulty is None:
            break
        group = domain_of[name]
        if difficulty == "hard":
            # Return, growth and profit tools can answer overlapping requests.
            # Use a different financial operation for these requests.
            finance_decoys = {
                "project_investment_growth": "calculate_quarterly_dividend",
                "investment_profit": "monthly_mortgage_payment",
                "compound_interest": "calculate_quarterly_dividend",
                "cagr": "monthly_mortgage_payment",
            }
            choices = [finance_decoys.get(name, PAIRS[name])]
        elif difficulty == "medium":
            choices = sorted(group - {name, PAIRS[name]})
            # Avoid aliases or interchangeable operations in the same domain.
            aliases = [
                {"calculate_standard_deviation", "std_deviation"},
                {"compound_interest", "project_investment_growth", "investment_profit",
                 "calculate_investment_return", "cagr"},
            ]
            for related in aliases:
                if name in related:
                    choices = [item for item in choices if item not in related]
        else:
            choices = sorted(decoys.keys() - group)
        selected = rng.sample(choices, min(len(choices), rng.choice([1, 1, 2, 3])))
        tools = [decoys[item][0] for item in selected]
        origin = {
            "source": "extension_pool", "line": index + 1, "category": "irrelevance",
            "difficulty": difficulty, "removed": name,
            "decoys": {item: decoys[item][1] for item in selected},
        }
        negatives[difficulty].append((make_row(system, tools, query, "[]"), origin))
        excluded.add(key)
    if {k: len(v) for k, v in negatives.items()} != targets:
        raise ValueError(f"Too few negatives: {[(k,len(v)) for k,v in negatives.items()]}")

    remaining = Counter(simple=5000, multiple=4000, parallel=3500, parallel_multiple=3500)
    enhanced = []
    for index in indices:
        system, tools, query, target = pool[index]
        key = query.strip().casefold()
        if key in excluded:
            continue
        calls = json.loads(target)
        if not 1 <= len(calls) <= 6:
            continue
        converted = [convert_tool(tool) for tool in tools]
        if not valid_calls(converted, calls):
            continue
        kind = category(converted, calls)
        if kind == "multiple" and remaining["simple"] and (
            not remaining["multiple"] or rng.random() < 0.45
        ):
            converted = [tool for tool in converted if tool["name"] == calls[0]["name"]]
            kind = "simple"
        if not remaining[kind]:
            continue
        if kind == "parallel":
            converted = [tool for tool in converted if tool["name"] == calls[0]["name"]]
        rng.shuffle(converted)
        origin = {"source": "extension_pool", "line": index + 1, "category": kind}
        enhanced.append((make_row(system, converted, query, target), origin))
        remaining[kind] -= 1
        excluded.add(key)
        if not remaining.total():
            break
    if remaining.total():
        raise ValueError(f"Not enough valid samples: {remaining}")
    augmented = baseline.copy()
    for level, examples in negatives.items():
        augmented.extend(examples[:targets[level] // 8])
        enhanced.extend(examples)
    rng.shuffle(augmented)
    rng.shuffle(enhanced)
    stats = {
        "seed": seed, "B_original_rows_failing_D_checks": len(conflicts),
        "initial_conflict_lines": conflicts,
        "B": emit(output / "B.jsonl", baseline),
        "C": emit(output / "C.jsonl", augmented),
        "D": emit(output / "D.jsonl", enhanced),
        "D_negative_targets": targets,
    }
    print(json.dumps(stats, indent=2))
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STAGE3_DATA)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Select another --output to rebuild.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as work:
        staging = Path(work) / "datasets"
        staging.mkdir()
        build(staging, args.seed)
        staging.rename(args.output)
