"""Greedy validation on held-out training-pool rows with exact labeled arguments."""
from collections import Counter
import json

import torch
from transformers import Trainer

from stage1_eval import parse_calls, render_chatml, score
from stage3_data import category, unpack


class GenerationTrainer(Trainer):
    def prepare_references(self, path, limit):
        self.references = []
        with path.open() as source:
            for line in source:
                system, tools, query, target = unpack(json.loads(line))
                calls = json.loads(target)
                expected = []
                for call in calls:
                    args = call["arguments"]
                    expected.append((call["name"], {k: [v] for k, v in args.items()}, set(args)))
                user = json.loads(line)["messages"][1]["content"]
                self.references.append((render_chatml(system, user), category(tools, calls), expected))
                if len(self.references) == limit:
                    break

    @torch.inference_mode()
    def generation_metrics(self):
        tokenizer = self.processing_class
        eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
        correct, counts = Counter(), Counter()
        batch_size = self.args.per_device_eval_batch_size
        for start in range(0, len(self.references), batch_size):
            batch = self.references[start:start + batch_size]
            inputs = tokenizer([row[0] for row in batch], padding=True, padding_side="left",
                               add_special_tokens=False, return_tensors="pt").to(self.model.device)
            with self.compute_loss_context_manager():
                output = self.model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                             use_cache=True, eos_token_id=sorted(eos),
                                             pad_token_id=tokenizer.pad_token_id)
            for (_, label, expected), ids in zip(batch, output[:, inputs.input_ids.shape[1]:].tolist()):
                stop = next((i for i, token in enumerate(ids) if token in eos), len(ids))
                raw = tokenizer.decode(ids[:stop], clean_up_tokenization_spaces=False)
                counts[label] += 1
                correct[label] += score(parse_calls(raw), expected) == "correct"
        metrics = {f"eval_{label}_accuracy": correct[label] / n for label, n in counts.items()}
        metrics["eval_call_accuracy"] = sum(correct.values()) / sum(counts.values())
        return metrics

    def evaluation_loop(self, *args, **kwargs):
        result = super().evaluation_loop(*args, **kwargs)
        result.metrics.update(self.generation_metrics())
        return result
