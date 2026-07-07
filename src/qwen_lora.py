from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


DEFAULT_PRIMARY_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_FALLBACK_MODEL = "Qwen/Qwen3-0.6B"


def prepare_qwen_lora_run(
    training_data: Path,
    output_dir: Path,
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    max_examples: int | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    row_count = count_jsonl_rows(training_data)
    usable_rows = min(row_count, max_examples) if max_examples else row_count
    manifest = {
        "name": "qwen_lora_run",
        "status": "prepared",
        "primary_model": primary_model,
        "fallback_model": fallback_model,
        "training_data": str(training_data),
        "available_rows": row_count,
        "planned_rows": usable_rows,
        "adapter_output_dir": str(output_dir / "qwen_lora_adapter"),
        "training_intent": (
            "Fine-tune a local Qwen adapter on leakage-safe tennis match-summary "
            "examples. Final probability calibration remains outside the LM."
        ),
        "recommended_hyperparameters": {
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "learning_rate": 2e-4,
            "epochs": 1,
            "max_sequence_length": 2048,
        },
        "optional_dependency_extra": "qwen",
        "required_optional_packages": ["transformers", "peft", "accelerate", "datasets"],
        "smoke_training_command": (
            "prepare-qwen-lora train --manifest "
            f"{output_dir / 'qwen_lora_run.json'} --model {fallback_model} "
            "--max-examples 2 --max-steps 1 --adapter-output-dir "
            f"{output_dir / 'qwen_lora_smoke_adapter'}"
        ),
    }
    path = output_dir / "qwen_lora_run.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train_qwen_lora_from_manifest(manifest_path: Path) -> dict[str, object]:
    return train_qwen_lora(
        manifest_path=manifest_path,
        model_name=None,
        max_examples=None,
        max_steps=None,
        adapter_output_dir=None,
    )


def train_qwen_lora(
    manifest_path: Path,
    model_name: str | None = None,
    max_examples: int | None = None,
    max_steps: int | None = None,
    adapter_output_dir: Path | None = None,
) -> dict[str, object]:
    try:
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Qwen LoRA training requires optional packages: transformers, peft, "
            "accelerate, and datasets. Install them before running training."
        ) from exc

    manifest = json.loads(manifest_path.read_text())
    training_data = Path(manifest["training_data"])
    resolved_model_name = model_name or manifest["primary_model"]
    resolved_adapter_output_dir = adapter_output_dir or Path(manifest["adapter_output_dir"])
    hyperparameters = manifest["recommended_hyperparameters"]
    planned_rows = int(manifest.get("planned_rows", 0)) or None
    row_limit = min(planned_rows, max_examples) if planned_rows and max_examples else (
        max_examples or planned_rows
    )
    examples = read_qwen_examples(training_data, row_limit)
    if not examples:
        raise ValueError(f"No Qwen training examples found in {training_data}")

    tokenizer = AutoTokenizer.from_pretrained(resolved_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        resolved_model_name, trust_remote_code=True
    )
    lora_config = LoraConfig(
        r=hyperparameters["lora_rank"],
        lora_alpha=hyperparameters["lora_alpha"],
        lora_dropout=hyperparameters["lora_dropout"],
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)

    dataset = Dataset.from_list(
        [{"text": format_chat_example(example, tokenizer)} for example in examples]
    )

    def tokenize(batch: dict[str, list[str]]) -> dict[str, object]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=hyperparameters["max_sequence_length"],
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    training_args = {
        "output_dir": str(resolved_adapter_output_dir),
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": hyperparameters["learning_rate"],
        "num_train_epochs": hyperparameters["epochs"],
        "logging_steps": 10,
        "save_strategy": "epoch",
        "report_to": [],
    }
    if max_steps is not None and max_steps > 0:
        training_args["max_steps"] = max_steps
        training_args["save_strategy"] = "no"
    args = TrainingArguments(**training_args)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    train_output = trainer.train()
    model.save_pretrained(resolved_adapter_output_dir)
    tokenizer.save_pretrained(resolved_adapter_output_dir)
    result = {
        "status": "trained",
        "adapter_output_dir": str(resolved_adapter_output_dir),
        "training_rows": len(examples),
        "model": resolved_model_name,
        "max_steps": max_steps,
        "train_metrics": {
            key: _json_safe_metric(value) for key, value in train_output.metrics.items()
        },
    }
    (resolved_adapter_output_dir / "training_result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def _json_safe_metric(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return value


def check_qwen_environment() -> dict[str, object]:
    packages = {}
    for package in ["transformers", "peft", "accelerate", "datasets"]:
        try:
            module = __import__(package)
            packages[package] = {
                "available": True,
                "version": getattr(module, "__version__", "unknown"),
            }
        except ImportError:
            packages[package] = {"available": False, "version": None}
    return {
        "status": "ready"
        if all(item["available"] for item in packages.values())
        else "missing_packages",
        "packages": packages,
    }


def read_qwen_examples(path: Path, limit: int | None = None) -> list[dict[str, object]]:
    opener = gzip.open if path.suffix == ".gz" else open
    examples = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            examples.append(json.loads(line))
            if limit is not None and len(examples) >= limit:
                break
    return examples


def format_chat_example(example: dict[str, object], tokenizer: object) -> str:
    messages = example["messages"]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def count_jsonl_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare or train a local Qwen LoRA run.")
    subparsers = parser.add_subparsers(dest="command")

    prepare = subparsers.add_parser("prepare", help="Write a Qwen LoRA run manifest.")
    prepare.add_argument(
        "--training-data",
        type=Path,
        default=Path("data/research/corrected_path/qwen_match_summaries.jsonl.gz"),
    )
    prepare.add_argument(
        "--output-dir", type=Path, default=Path("data/research/corrected_path")
    )
    prepare.add_argument("--primary-model", default=DEFAULT_PRIMARY_MODEL)
    prepare.add_argument("--fallback-model", default=DEFAULT_FALLBACK_MODEL)
    prepare.add_argument("--max-examples", type=int, default=0)

    train = subparsers.add_parser("train", help="Train the Qwen LoRA adapter from a manifest.")
    train.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/research/corrected_path/qwen_lora_run.json"),
    )
    train.add_argument("--model", default=None)
    train.add_argument("--max-examples", type=int, default=0)
    train.add_argument("--max-steps", type=int, default=0)
    train.add_argument("--adapter-output-dir", type=Path, default=None)

    subparsers.add_parser("check", help="Check optional Qwen training packages.")
    parser.set_defaults(command="prepare")
    normalized_argv = argv
    if normalized_argv is None:
        import sys

        normalized_argv = sys.argv[1:]
    if normalized_argv and normalized_argv[0].startswith("-"):
        normalized_argv = ["prepare", *normalized_argv]
    return parser.parse_args(normalized_argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "train":
        result = train_qwen_lora(
            manifest_path=args.manifest,
            model_name=args.model,
            max_examples=None if args.max_examples <= 0 else args.max_examples,
            max_steps=None if args.max_steps <= 0 else args.max_steps,
            adapter_output_dir=args.adapter_output_dir,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "check":
        print(json.dumps(check_qwen_environment(), indent=2))
    else:
        max_examples = None if args.max_examples <= 0 else args.max_examples
        manifest = prepare_qwen_lora_run(
            args.training_data,
            args.output_dir,
            args.primary_model,
            args.fallback_model,
            max_examples,
        )
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
