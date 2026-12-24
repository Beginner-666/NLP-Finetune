"""Evaluate local Qwen Base or a LoRA adapter on the course dev or test split."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path

from config import BENCHMARK, MODEL, RESULTS_DIR


CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
OUTCOMES = ("correct", "format", "no_call", "call_count", "tool", "arguments")


def training_eos(config):
    token = config.eos_token_id
    if isinstance(token, list) and token:
        token = token[0]
    if not isinstance(token, int) or not 0 <= token < config.vocab_size:
        raise ValueError("Missing or invalid base model EOS")
    return token


def load_jsonl(path):
    records = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["id"] in records:
                raise ValueError(f"Duplicate ID in {path}: {row['id']}")
            records[row["id"]] = row
    return records


def render_chatml(system, user):
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def flat_properties(parameters):
    return parameters["properties"] if "properties" in parameters else parameters


def a_type(spec):
    kind = spec.get("type")
    if kind == "array":
        items = spec.get("items")
        return f"List[{a_type(items)}]" if isinstance(items, dict) else "list"
    if kind == "tuple":
        items = spec.get("items") or {}
        inner = a_type(items) if items else "float"
        return f"Tuple[{inner}, {inner}]"
    return {"string": "str", "integer": "int", "boolean": "bool", "dict": "Dict"}.get(kind, kind)


def tools_for_scheme(tools, scheme):
    if scheme == "original":
        return tools
    if scheme == "b":
        from stage3_data import convert_tool

        # This ablation deliberately re-encodes the flat view with training rules.
        # The original definitions remain untouched for scoring.
        converted = [convert_tool(tool) for tool in tools_for_scheme(tools, "a")]
        for original, result in zip(tools, converted):
            params = original["parameters"]
            if "properties" in params and isinstance(params.get("required"), list):
                result["parameters"]["required"] = list(params["required"])
        return converted
    flattened = []
    for tool in tools:
        parameters = tool.get("parameters", {})
        properties = flat_properties(parameters)
        required = set(parameters.get("required", []))
        flat_parameters = {}
        for key, raw_spec in properties.items():
            spec = dict(raw_spec)
            type_name = a_type(spec)
            spec.pop("items", None)
            if key not in required and "default" not in spec:
                type_name += ", optional"
            spec["type"] = type_name
            flat_parameters[key] = spec
        flattened.append({**{k: v for k, v in tool.items() if k != "parameters"}, "parameters": flat_parameters})
    return flattened


def render_prompt(question, system, user_format, tool_scheme="original"):
    tools = json.dumps(
        tools_for_scheme(question["function"], tool_scheme),
        ensure_ascii=False, separators=(",", ":"),
    )
    query = question["question"][0][0]["content"]
    user = user_format.replace("<原始工具定义数组的紧凑JSON序列化>", tools, 1)
    user = user.replace("<原始query，不改写>", query, 1)
    return render_chatml(system, user)


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


DECODER = json.JSONDecoder(parse_constant=reject_constant, object_pairs_hook=unique_keys)


def parse_prefix(raw):
    text = raw.lstrip(" \t\r\n")
    try:
        calls, end = DECODER.raw_decode(text)
    except ValueError:
        return None, None
    if isinstance(calls, list) and all(
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and isinstance(call.get("arguments"), dict)
        for call in calls
    ):
        return calls, text[end:]
    return None, None


def parse_calls(raw):
    return parse_prefix(raw)[0]


def stop_ids(config, tokenizer):
    native = config.eos_token_id
    ids = set(native if isinstance(native, list) else [native])
    ids.update((tokenizer.eos_token_id, tokenizer.get_added_vocab().get("<|im_end|>")))
    return sorted(ids - {None})


class ArrayStop:
    """Track each sequence independently, before generate pads completed rows."""
    def __init__(self, tokenizer, prompt_width):
        self.tokenizer = tokenizer
        self.prompt_width = prompt_width
        self.lengths = {}

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        ids = input_ids[:, self.prompt_width:]
        for i, row in enumerate(ids.tolist()):
            if i in self.lengths:
                continue
            raw = self.tokenizer.decode(row, clean_up_tokenization_spaces=False)
            if parse_calls(raw) is not None:
                self.lengths[i] = len(row)
        return torch.tensor([i in self.lengths for i in range(len(ids))], device=ids.device)


def decode_output(tokenizer, ids, eos, array_length=None):
    if array_length is not None:
        ids = ids[:array_length]
    end = next((i for i, token in enumerate(ids) if token in eos), len(ids))
    stop_id = ids[end] if end < len(ids) else None
    reason = "eos" if stop_id is not None else ("array" if array_length else "max_new_tokens")
    raw = tokenizer.decode(ids[:end], clean_up_tokenization_spaces=False)
    calls, tail = parse_prefix(raw)
    return dict(raw_output=raw, prediction=calls, generated_tokens=end + int(stop_id is not None),
                stop_reason=reason, stop_token_id=stop_id,
                has_trailing_text=None if tail is None else bool(tail.strip()))


def inference_dtype(device):
    import torch
    if torch.device(device).type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def same_json(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_json(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_json(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def reference_calls(question, answer):
    tools = {tool["name"]: tool["parameters"] for tool in question["function"]}
    calls = []
    for entry in answer["ground_truth"]:
        for name, arguments in entry.items():
            if name not in tools:
                # The course uses an unqualified reference name in simple_363.
                matches = [tool for tool in tools if tool.rsplit(".", 1)[-1] == name]
                if len(matches) != 1:
                    raise ValueError(f"Cannot align tool {name!r} in {question['id']}")
                name = matches[0]
            required = set(tools[name].get("required", []))
            calls.append((name, arguments, required))
    return calls


def arguments_match(actual, expected, required):
    if actual.keys() - expected.keys():
        return False
    for key, candidates in expected.items():
        if key in actual:
            if not any(same_json(actual[key], candidate) for candidate in candidates):
                return False
        elif key in required or "" not in candidates:
            return False
    return True


def score(calls, expected):
    if calls is None:
        return "format"
    if not expected:
        return "no_call" if calls else "correct"
    if len(calls) != len(expected):
        return "call_count"
    if Counter(call["name"] for call in calls) != Counter(name for name, _, _ in expected):
        return "tool"

    edges = [
        [
            index for index, (name, arguments, required) in enumerate(expected)
            if call["name"] == name and arguments_match(call["arguments"], arguments, required)
        ]
        for call in calls
    ]
    assigned = {}

    def assign(prediction, seen):
        for reference in edges[prediction]:
            if reference in seen:
                continue
            seen.add(reference)
            if reference not in assigned or assign(assigned[reference], seen):
                assigned[reference] = prediction
                return True
        return False

    return "correct" if all(assign(i, set()) for i in range(len(calls))) else "arguments"


def summarize(counts):
    result = {}
    for category, buckets in counts.items():
        total = sum(buckets.values())
        result[category] = {
            "total": total,
            "accuracy": buckets["correct"] / total if total else None,
            "outcomes": {key: buckets[key] for key in OUTCOMES},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--adapter", type=Path, help="Evaluate a saved LoRA adapter.")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--tool-scheme", choices=("original", "a", "b"), default="original",
                        help="Tool-definition format shown to the model: original benchmark, A flat, or B nested.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--stop-at-array", action="store_true",
                        help="Stop on a complete call array. Default measures natural termination.")
    parser.add_argument("--quick100", action="store_true")
    parser.add_argument("--limit", type=int, help="Only process the first N selected questions.")
    args = parser.parse_args()
    if args.quick100 and args.split != "dev":
        parser.error("--quick100 only applies to dev")
    if min(args.batch_size, args.max_new_tokens, args.limit or 1) < 1 or args.limit == 0:
        parser.error("batch size, token budget and limit must be positive")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    questions = load_jsonl(args.benchmark / f"{args.split}_questions.jsonl")
    answers = load_jsonl(args.benchmark / f"{args.split}_answers.jsonl")
    if questions.keys() != answers.keys():
        raise ValueError("Benchmark question and answer IDs differ")
    ids = list(questions)
    if args.quick100:
        with (args.benchmark / "quick100_ids.csv").open(encoding="utf-8-sig") as source:
            ids = [row["id"] for row in csv.DictReader(source)]
    ids = ids[:args.limit]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty selection or duplicate question IDs")
    references = {qid: reference_calls(questions[qid], answers[qid]) for qid in ids}
    system = (args.benchmark / "system_prompt.txt").read_text(encoding="utf-8").rstrip("\n")
    user_format = (args.benchmark / "user_message_format.txt").read_text(encoding="utf-8").rstrip("\n")

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = inference_dtype(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=dtype
    ).to(device).eval()

    eos = stop_ids(model.config, tokenizer)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
    prefix = ("stage2" if args.adapter else "stage1") + "-" + args.split
    output = args.output or RESULTS_DIR / datetime.now().strftime(f"{prefix}-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "benchmark": str(args.benchmark.resolve()),
        "selection": "quick100" if args.quick100 else args.split,
        "stop_at_array": args.stop_at_array,
        "limit": args.limit,
        "questions": len(ids),
        "device": device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "prompt_template": "ChatML completion with the supplied system and user text",
        "tool_scheme": args.tool_scheme,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "eos_token_ids": eos,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    counts = {category: Counter() for category in ("overall", *CATEGORIES)}
    stops = Counter()
    trailing = clean_eos = 0
    with torch.inference_mode(), (output / "predictions.jsonl").open("w", encoding="utf-8") as predictions:
        for start in range(0, len(ids), args.batch_size):
            batch = ids[start:start + args.batch_size]
            prompts = [render_prompt(questions[qid], system, user_format, args.tool_scheme) for qid in batch]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
            stopper = ArrayStop(tokenizer, inputs.input_ids.shape[1]) if args.stop_at_array else None
            generated = model.generate(
                stopping_criteria=transformers.StoppingCriteriaList([stopper]) if stopper else None,
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
            )
            continuations = generated[:, inputs.input_ids.shape[1]:].tolist()
            for i, (qid, prompt, token_ids) in enumerate(zip(batch, prompts, continuations)):
                decoded = decode_output(tokenizer, token_ids, eos, stopper.lengths.get(i) if stopper else None)
                stops[decoded["stop_reason"]] += 1
                trailing += decoded["has_trailing_text"] is True
                clean_eos += decoded["stop_reason"] == "eos" and decoded["has_trailing_text"] is False
                outcome = score(decoded["prediction"], references[qid])
                category = qid.rsplit("_", 1)[0]
                counts["overall"][outcome] += 1
                counts[category][outcome] += 1
                row = {
                    "id": qid, "category": category, "input": prompt, **decoded,
                    "ground_truth": answers[qid]["ground_truth"],
                    "correct": outcome == "correct", "outcome": outcome,
                }
                predictions.write(json.dumps(row, ensure_ascii=False) + "\n")
            predictions.flush()
            print(f"{min(start + len(batch), len(ids))}/{len(ids)}", flush=True)

    report = summarize(counts)
    report["overall"]["generation"] = {
        "stops": dict(stops), "with_trailing_text": trailing,
        "clean_array_eos": clean_eos,
        "natural_clean_rate": None if args.stop_at_array or not ids else clean_eos / len(ids),
    }
    summary = json.dumps(report, indent=2)
    (output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Output: {output.resolve()}")


if __name__ == "__main__":
    main()
