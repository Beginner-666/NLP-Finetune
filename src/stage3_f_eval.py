"""Greedy validation on labeled training-pool rows, using the exact encoded prompts."""
from collections import Counter
import json

import torch
from transformers import Trainer

from stage1_eval import decode_output, score, stop_ids
from stage3_data import category, unpack


class GenerationTrainer(Trainer):
    prediction_path = None

    def prepare_references(self, path, examples):
        self.references = []
        with path.open(encoding="utf-8") as source:
            for example in examples:
                _, tools, _, target = unpack(json.loads(next(source)))
                calls = json.loads(target)
                expected = []
                for call in calls:
                    args = call["arguments"]
                    expected.append((call["name"], {k: [v] for k, v in args.items()}, set(args)))
                width = next(i for i, token in enumerate(example["labels"]) if token >= 0)
                self.references.append((example["input_ids"][:width], category(tools, calls), expected))

    @torch.inference_mode()
    def generation_metrics(self):
        tokenizer = self.processing_class
        eos = stop_ids(self.model.config, tokenizer)
        correct, counts = Counter(), Counter()
        batch_size = self.args.per_device_eval_batch_size
        records = []
        for start in range(0, len(self.references), batch_size):
            batch = self.references[start:start + batch_size]
            inputs = tokenizer.pad([{"input_ids": ids} for ids, _, _ in batch], padding=True,
                                   padding_side="left", return_tensors="pt").to(self.model.device)
            with self.accelerator.autocast():
                output = self.model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                             use_cache=True, eos_token_id=eos,
                                             pad_token_id=tokenizer.pad_token_id)
            for (_, label, expected), ids in zip(batch, output[:, inputs.input_ids.shape[1]:].tolist()):
                decoded = decode_output(tokenizer, ids, eos)
                outcome = score(decoded["prediction"], expected)
                counts[label] += 1
                correct[label] += outcome == "correct"
                records.append(dict(line=len(records) + 1, category=label, outcome=outcome, **decoded))
        if self.prediction_path:
            with self.prediction_path.open("x", encoding="utf-8") as dest:
                for row in records:
                    print(json.dumps(row, ensure_ascii=False), file=dest)
        metrics = {f"eval_{label}_accuracy": correct[label] / n for label, n in counts.items()}
        metrics["eval_call_accuracy"] = sum(correct.values()) / len(records)
        return metrics

    def evaluation_loop(self, *args, **kwargs):
        result = super().evaluation_loop(*args, **kwargs)
        result.metrics.update(self.generation_metrics())
        return result
