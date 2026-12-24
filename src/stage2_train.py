"""Train a LoRA adapter on the course's initial supervised dataset."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

from config import MODEL, RESULTS_DIR, TRAIN_DIR
from stage1_eval import parse_prefix, render_chatml, training_eos
from stage3_data import convert_tool, is_nested, make_row, unpack


IGNORE = -100


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_examples(path, tokenizer, max_length, limit, *, end_id, schema=None):
    """Detect training format. Only adapt flat validation tools to a nested training format."""
    observed = None
    features = []
    inspection = None
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if limit is not None and len(features) >= limit:
                break
            row = json.loads(line)
            messages = row["messages"]
            location = f"{path}:{line_number}"
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Unexpected message roles at {location}")
            system, user, answer = [message["content"] for message in messages]
            _, tools, query, _ = unpack(row)
            formats = {"nested" if is_nested(tool) else "flat" for tool in tools}
            if len(formats) != 1 or (observed and observed not in formats):
                raise ValueError(f"Mixed or missing tool formats at {location}")
            observed = formats.pop()
            if schema and schema != observed:
                if schema != "nested":
                    raise ValueError(f"Expected flat validation tools at {location}")
                converted = [convert_tool(tool) for tool in tools]
                user = make_row(system, converted, query, answer)["messages"][1]["content"]
            calls, tail = parse_prefix(answer)
            if calls is None or tail.strip():
                raise ValueError(f"Invalid assistant target at {location}")

            prompt = render_chatml(system, user)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            answer_ids = tokenizer.encode(answer, add_special_tokens=False)
            input_ids = prompt_ids + answer_ids + [end_id]
            if end_id in answer_ids or tokenizer.decode(answer_ids, clean_up_tokenization_spaces=False) != answer:
                raise ValueError(f"Unexpected token boundary at {location}")
            if len(input_ids) > max_length:
                raise ValueError(
                    f"{location} has {len(input_ids)} tokens. Increase --max-length to keep the full target."
                )
            labels = [IGNORE] * len(prompt_ids) + input_ids[len(prompt_ids):]
            features.append({"input_ids": input_ids, "labels": labels})
            if inspection is None:
                inspection = {
                    "source": location,
                    "source_schema": observed, "schema": schema or observed,
                    "prompt": tokenizer.decode(prompt_ids, clean_up_tokenization_spaces=False),
                    "supervised_text": tokenizer.decode(
                        input_ids[len(prompt_ids):], clean_up_tokenization_spaces=False
                    ),
                    "prompt_tokens": len(prompt_ids),
                    "supervised_tokens": len(input_ids) - len(prompt_ids),
                    "last_token_id": input_ids[-1],
                }
    if not features:
        raise ValueError(f"No examples in {path}")
    return features, inspection


def dataset_stats(features):
    return {
        "examples": len(features),
        "longest_sequence": max(len(row["input_ids"]) for row in features),
        "input_tokens": sum(len(row["input_ids"]) for row in features),
        "supervised_tokens": sum(len(row["labels"]) - row["labels"].count(IGNORE) for row in features),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--train-file", type=Path, default=TRAIN_DIR / "initial_train.jsonl")
    parser.add_argument("--validation-file", type=Path, default=TRAIN_DIR / "validation.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--generation-validation", action="store_true")
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "gradient_accumulation", "max_length", "train_limit",
                "validation_limit", "learning_rate", "save_total_limit"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")

    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    end_id = training_eos(AutoConfig.from_pretrained(args.model, local_files_only=True))
    # Trainer aligns the model to the tokenizer. Keep both on the base model's EOS.
    tokenizer.eos_token = tokenizer.convert_ids_to_tokens(end_id)
    if tokenizer.eos_token_id != end_id:
        raise ValueError("The base EOS is not available in the tokenizer")
    train, train_example = read_examples(
        args.train_file, tokenizer, args.max_length, args.train_limit, end_id=end_id
    )
    validation, validation_example = read_examples(
        args.validation_file, tokenizer, args.max_length, args.validation_limit,
        end_id=end_id, schema=train_example["schema"],
    )
    inspection = {"train": train_example, "validation": validation_example}
    if args.resume_from_checkpoint:
        previous = Path(args.resume_from_checkpoint).parent / "encoding_check.json"
        if previous.exists():
            saved = json.loads(previous.read_text(encoding="utf-8"))
            for split, current in inspection.items():
                if saved[split]["last_token_id"] != end_id or saved[split].get("schema") != current["schema"]:
                    parser.error(f"Incompatible {split} EOS or tool format in {previous}")
    data_stats = {"train": dataset_stats(train), "validation": dataset_stats(validation)}
    if args.inspect_only:
        print(json.dumps({"data": data_stats, "examples": inspection}, ensure_ascii=False, indent=2))
        return

    import accelerate
    import peft
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    training_args = TrainingArguments(
        output_dir=str(args.output or RESULTS_DIR / datetime.now().strftime("stage2-%Y%m%d-%H%M%S-%f")),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_call_accuracy" if args.generation_validation else "eval_loss",
        prediction_loss_only=True,
        save_total_limit=args.save_total_limit,
        logging_steps=10,
        logging_first_step=True,
        report_to="none",
        seed=args.seed,
    )
    if training_args.world_size != 1 or (use_cuda and torch.cuda.device_count() != 1):
        parser.error("Expose exactly one GPU with CUDA_VISIBLE_DEVICES for this training script.")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True)
    model.config.use_cache = False
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    output = Path(training_args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "encoding_check.json", inspection)
    save_json(output / "run_config.json", {
        "model": str(args.model.resolve()),
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "train_file": str(args.train_file.resolve()),
        "validation_file": str(args.validation_file.resolve()),
        "versions": {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "accelerate": accelerate.__version__,
        },
        "data": data_stats,
        "max_length": args.max_length,
        "target_eos_id": end_id,
        "schema": train_example["schema"],
        "validation_source_schema": validation_example["source_schema"],
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total,
        "lora": {
            "r": lora.r, "alpha": lora.lora_alpha, "dropout": lora.lora_dropout,
            "target_modules": sorted(lora.target_modules),
        },
        "training_arguments": training_args.to_dict(),
    })
    print(f"Encoding inspection saved to {output / 'encoding_check.json'}", flush=True)
    if args.generation_validation:
        from stage3_f_eval import GenerationTrainer
        Trainer = GenerationTrainer
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE),
    )
    if args.generation_validation:
        trainer.prepare_references(args.validation_file, validation)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    train_metrics = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint).metrics
    elapsed = perf_counter() - start
    trainer.save_model(str(output / "adapter"))
    save_json(output / "trainer_history.json", trainer.state.log_history)
    save_json(output / "train_summary.json", {
        "metrics": train_metrics,
        "elapsed_seconds": elapsed,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": min(row["eval_loss"] for row in trainer.state.log_history if "eval_loss" in row),
        **({"best_call_accuracy": trainer.state.best_metric} if args.generation_validation else {}),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
        "gpu": torch.cuda.get_device_name() if use_cuda else None,
    })
    print(f"Adapter: {output.resolve() / 'adapter'}")


if __name__ == "__main__":
    main()
