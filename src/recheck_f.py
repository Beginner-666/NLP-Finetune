"""Re-evaluate retained checkpoints on course validation without changing the training run."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from config import MODEL, RESULTS_DIR, TRAIN_DIR
from stage1_eval import inference_dtype, training_eos
from stage2_train import IGNORE, read_examples, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training run containing checkpoint-* directories")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--validation-file", type=Path, default=TRAIN_DIR / "validation.jsonl")
    parser.add_argument("--schema", choices=("flat", "nested"), default="flat")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    checkpoints = sorted(p for p in args.run.glob("checkpoint-*") if (p / "adapter_config.json").is_file())
    if not checkpoints:
        parser.error("No adapter checkpoints found in the specified run")

    import torch
    from peft import PeftModel
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                              DataCollatorForSeq2Seq, TrainingArguments)
    from stage3_f_eval import GenerationTrainer

    output = args.output or RESULTS_DIR / datetime.now().strftime("recheck-%Y%m%d-%H%M%S-%f")
    config = json.loads((args.run / "run_config.json").read_text())
    inspection = json.loads((args.run / "encoding_check.json").read_text())
    # Historical adapters may have been trained with a different target EOS.
    end_id = inspection["train"]["last_token_id"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    native = training_eos(AutoConfig.from_pretrained(args.model, local_files_only=True))
    tokenizer.eos_token = tokenizer.convert_ids_to_tokens(native)
    data, example = read_examples(args.validation_file, tokenizer, config["max_length"], args.limit,
                                  end_id=end_id, schema=args.schema)
    output.mkdir(parents=True, exist_ok=False)
    dtype = inference_dtype("cuda" if torch.cuda.is_available() else "cpu")
    options = TrainingArguments(output_dir=str(output), prediction_loss_only=True, report_to="none",
                                per_device_eval_batch_size=config["training_arguments"]["per_device_eval_batch_size"],
                                bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16)
    metrics = {}
    summary = dict(run=str(args.run.resolve()), validation_file=str(args.validation_file.resolve()),
                   total=len(data), example=example, metrics=metrics)
    for checkpoint in checkpoints:
        base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True)
        model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False)
        model.config.use_cache = False
        trainer = GenerationTrainer(
            model=model, args=options, eval_dataset=data, processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=IGNORE),
        )
        trainer.prepare_references(args.validation_file, data)
        trainer.prediction_path = output / (checkpoint.name + ".jsonl")
        metrics[checkpoint.name] = trainer.evaluate()
        save_json(output / "summary.json", summary)
        del trainer, model, base
    summary["lowest_loss_checkpoint"] = min(metrics, key=lambda k: metrics[k]["eval_loss"])
    save_json(output / "summary.json", summary)
    print(output)


if __name__ == "__main__":
    main()
