from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from src.qwen_lora import read_qwen_examples


def evaluate_qwen_adapter(
    adapter_path: Path,
    examples_path: Path,
    output_path: Path,
    max_examples: int | None = None,
    start_offset: int = 0,
    max_new_tokens: int = 96,
    batch_size: int = 4,
    score_winner_logprobs: bool = False,
    existing_report_path: Path | None = None,
) -> dict[str, object]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Qwen evaluation requires optional packages: transformers, peft, "
            "accelerate, datasets, and torch."
        ) from exc

    read_limit = None if max_examples is None else start_offset + max_examples
    examples = read_qwen_examples(examples_path, read_limit)
    if start_offset:
        examples = examples[start_offset:]
    if not examples:
        raise ValueError(f"No Qwen examples found in {examples_path}")

    tokenizer, model, device = load_qwen_adapter(adapter_path)

    if existing_report_path is not None:
        report = rescore_existing_report(
            existing_report_path,
            examples,
            model,
            tokenizer,
            device,
            batch_size,
        )
        report["adapter_path"] = str(adapter_path)
        report["examples_path"] = str(examples_path)
        report["rescored_from"] = str(existing_report_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")
        return report

    rows = []
    for batch in chunked(examples, batch_size):
        prompts = [format_generation_prompt(example, tokenizer) for example in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prompt_width = inputs["input_ids"].shape[1]
        texts = tokenizer.batch_decode(
            generated[:, prompt_width:], skip_special_tokens=True
        )
        winner_score_batch = (
            score_winner_options_batch(model, tokenizer, prompts, device)
            if score_winner_logprobs
            else [None] * len(batch)
        )
        for example, text, winner_scores in zip(
            batch, texts, winner_score_batch, strict=True
        ):
            target = target_from_example(example)
            prediction = parse_json_prediction(text)
            rows.append(
                {
                    "match_id": example.get("metadata", {}).get("match_id"),
                    "target": target,
                    "prediction": prediction,
                    "winner_logprob_scores": winner_scores,
                    "raw_output": text,
                }
            )

    report = {
        "adapter_path": str(adapter_path),
        "examples_path": str(examples_path),
        "rows": len(rows),
        "start_offset": start_offset,
        "batch_size": batch_size,
        "metrics": evaluate_parsed_predictions(rows),
        "predictions": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_qwen_adapter(adapter_path: Path) -> tuple[object, object, object]:
    try:
        import torch
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Qwen evaluation requires optional packages: transformers, peft, "
            "accelerate, datasets, and torch."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoPeftModelForCausalLM.from_pretrained(adapter_path, local_files_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def rescore_existing_report(
    report_path: Path,
    examples: list[dict[str, object]],
    model: object,
    tokenizer: object,
    device: object,
    batch_size: int,
) -> dict[str, object]:
    report = json.loads(report_path.read_text())
    rows_by_match_id = {row.get("match_id"): row for row in report["predictions"]}
    missing = [
        example.get("metadata", {}).get("match_id")
        for example in examples
        if example.get("metadata", {}).get("match_id") not in rows_by_match_id
    ]
    if missing:
        raise ValueError(
            f"Existing report is missing {len(missing)} examples, first missing: {missing[0]}"
        )

    prompt_rows = []
    for example in examples:
        prompt = format_generation_prompt(example, tokenizer)
        prompt_rows.append(
            {
                "example": example,
                "prompt": prompt,
                "token_count": len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
            }
        )
    prompt_rows = sorted(prompt_rows, key=lambda row: row["token_count"])

    total_batches = (len(prompt_rows) + batch_size - 1) // batch_size
    for batch_number, batch in enumerate(chunked(prompt_rows, batch_size), start=1):
        prompts = [row["prompt"] for row in batch]
        scores = score_winner_options_batch(model, tokenizer, prompts, device)
        for row, winner_scores in zip(batch, scores, strict=True):
            example = row["example"]
            match_id = example.get("metadata", {}).get("match_id")
            rows_by_match_id[match_id]["winner_logprob_scores"] = winner_scores
        if batch_number == 1 or batch_number % 10 == 0 or batch_number == total_batches:
            print(
                f"rescored {min(batch_number * batch_size, len(prompt_rows))}/{len(prompt_rows)}",
                flush=True,
            )

    report["predictions"] = [
        rows_by_match_id[example.get("metadata", {}).get("match_id")]
        for example in examples
    ]
    report["rows"] = len(report["predictions"])
    report["batch_size"] = batch_size
    report["metrics"] = evaluate_parsed_predictions(report["predictions"])
    report["score_coverage"] = score_coverage(report["predictions"])
    return report


def merge_scored_reports(
    base_report_path: Path, chunk_paths: list[Path], output_path: Path
) -> dict[str, object]:
    if not chunk_paths:
        raise ValueError("At least one scored chunk path is required")
    base_report = json.loads(base_report_path.read_text())
    rows_by_match_id = {row.get("match_id"): row for row in base_report["predictions"]}
    merged_chunks = []
    scored_rows = 0
    for chunk_path in chunk_paths:
        chunk = json.loads(chunk_path.read_text())
        chunk_scored_rows = 0
        for row in chunk["predictions"]:
            match_id = row.get("match_id")
            if match_id not in rows_by_match_id:
                raise ValueError(f"Chunk {chunk_path} contains unknown match_id {match_id}")
            scores = row.get("winner_logprob_scores")
            if scores is not None:
                rows_by_match_id[match_id]["winner_logprob_scores"] = scores
                chunk_scored_rows += 1
        scored_rows += chunk_scored_rows
        merged_chunks.append({"path": str(chunk_path), "scored_rows": chunk_scored_rows})

    base_report["predictions"] = [
        rows_by_match_id[row.get("match_id")] for row in base_report["predictions"]
    ]
    base_report["rows"] = len(base_report["predictions"])
    base_report["metrics"] = evaluate_parsed_predictions(base_report["predictions"])
    base_report["score_coverage"] = score_coverage(base_report["predictions"])
    base_report["merged_scored_chunks"] = merged_chunks
    base_report["merged_scored_rows"] = scored_rows
    base_report["base_report_path"] = str(base_report_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(base_report, indent=2) + "\n")
    return base_report


def scored_chunk_paths_from_dir(chunk_dir: Path) -> list[Path]:
    if not chunk_dir.exists():
        raise FileNotFoundError(f"Scored chunk directory does not exist: {chunk_dir}")
    return sorted(
        path
        for path in chunk_dir.glob("*.json")
        if path.name != "chunk_manifest.json"
    )


def score_existing_report_chunks(
    adapter_path: Path,
    examples_path: Path,
    existing_report_path: Path,
    chunk_dir: Path,
    chunk_size: int = 64,
    batch_size: int = 8,
    start_offset: int = 0,
    max_chunks: int | None = None,
) -> dict[str, object]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if start_offset < 0:
        raise ValueError("start_offset must be non-negative")
    all_examples = read_qwen_examples(examples_path, None)
    selected = all_examples[start_offset:]
    if max_chunks is not None:
        selected = selected[: max_chunks * chunk_size]
    if not selected:
        raise ValueError("No examples selected for chunk scoring")

    chunk_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, model, device = load_qwen_adapter(adapter_path)
    written = []
    skipped = []
    for chunk_index, example_batch in enumerate(chunked(selected, chunk_size)):
        chunk_start = start_offset + chunk_index * chunk_size
        chunk_end = chunk_start + len(example_batch)
        chunk_path = chunk_dir / f"scored_{chunk_start:06d}_{chunk_end:06d}.json"
        if chunk_path.exists():
            skipped.append(str(chunk_path))
            print(f"skip existing {chunk_path}", flush=True)
            continue
        report = rescore_existing_report(
            existing_report_path,
            example_batch,
            model,
            tokenizer,
            device,
            batch_size,
        )
        report["chunk"] = {
            "start_offset": chunk_start,
            "end_offset": chunk_end,
            "chunk_size": len(example_batch),
            "examples_path": str(examples_path),
            "existing_report_path": str(existing_report_path),
        }
        chunk_path.write_text(json.dumps(report, indent=2) + "\n")
        written.append(str(chunk_path))
        print(f"wrote {chunk_path}", flush=True)

    manifest = {
        "adapter_path": str(adapter_path),
        "examples_path": str(examples_path),
        "existing_report_path": str(existing_report_path),
        "chunk_dir": str(chunk_dir),
        "chunk_size": chunk_size,
        "batch_size": batch_size,
        "start_offset": start_offset,
        "max_chunks": max_chunks,
        "written": written,
        "skipped": skipped,
    }
    (chunk_dir / "chunk_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def score_coverage(rows: list[dict[str, object]]) -> dict[str, float]:
    scored = sum(row.get("winner_logprob_scores") is not None for row in rows)
    total = len(rows)
    return {
        "winner_logprob_scored_rows": float(scored),
        "rows": float(total),
        "winner_logprob_coverage": float(scored / total) if total else 0.0,
    }


def score_winner_options_batch(
    model: object, tokenizer: object, prompts: list[str], device: object
) -> list[dict[str, float]]:
    import torch

    prefixes = [prompt + '{"winner_is_player_a": ' for prompt in prompts]
    label_token_ids = [
        _first_continuation_token_id(tokenizer, prefix, label)
        for prefix in prefixes
        for label in ("0", "1")
    ]
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        inputs = tokenizer(
            prefixes, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(device)
    finally:
        tokenizer.padding_side = old_padding_side
    attention = inputs["attention_mask"]
    with torch.no_grad():
        logits = model(**inputs).logits
        log_probs = torch.log_softmax(logits, dim=-1)
    rows = []
    for row_idx in range(len(prompts)):
        length = int(attention[row_idx].sum().item())
        score_position = length - 1
        token_0 = label_token_ids[row_idx * 2]
        token_1 = label_token_ids[row_idx * 2 + 1]
        score_0 = float(log_probs[row_idx, score_position, token_0].cpu())
        score_1 = float(log_probs[row_idx, score_position, token_1].cpu())
        probability_1 = float(np.exp(score_1 - np.logaddexp(score_0, score_1)))
        rows.append(
            {
                "logprob_0": score_0,
                "logprob_1": score_1,
                "margin_1_minus_0": score_1 - score_0,
                "probability_1": probability_1,
            }
        )
    return rows


def _first_continuation_token_id(tokenizer: object, prefix: str, continuation: str) -> int:
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(prefix + continuation, add_special_tokens=False)["input_ids"]
    continuation_ids = full_ids[len(prefix_ids) :]
    if not continuation_ids:
        raise ValueError(f"Could not tokenize continuation {continuation!r}")
    return int(continuation_ids[0])


def chunked(items: list[dict[str, object]], batch_size: int) -> list[list[dict[str, object]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [items[idx : idx + batch_size] for idx in range(0, len(items), batch_size)]


def format_generation_prompt(example: dict[str, object], tokenizer: object) -> str:
    messages = list(example["messages"])[:-1]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def target_from_example(example: dict[str, object]) -> dict[str, object]:
    assistant = list(example["messages"])[-1]
    return json.loads(assistant["content"])


def parse_json_prediction(text: str) -> dict[str, object] | None:
    for candidate in json_candidates(text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if "winner_is_player_a" in parsed or "total_points" in parsed:
            return parsed
    return None


def json_candidates(text: str) -> list[str]:
    candidates = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)
    candidates.extend(match.group(0) for match in re.finditer(r"\{[^{}]*\}", text))
    return candidates


def evaluate_parsed_predictions(rows: list[dict[str, object]]) -> dict[str, float]:
    parsed_rows = [row for row in rows if row["prediction"] is not None]
    winner_correct = []
    point_errors = []
    probability_targets = []
    probability_scores = []
    for row in parsed_rows:
        target = row["target"]
        prediction = row["prediction"]
        target_winner = _coerce_int(target.get("winner_is_player_a"))
        predicted_winner = _coerce_int(prediction.get("winner_is_player_a"))
        if target_winner is not None and predicted_winner is not None:
            winner_correct.append(float(target_winner == predicted_winner))
        target_points = _coerce_float(target.get("total_points"))
        predicted_points = _coerce_float(prediction.get("total_points"))
        if target_points is not None and predicted_points is not None:
            point_errors.append(abs(target_points - predicted_points))
        scored_probability = _coerce_float(
            (row.get("winner_logprob_scores") or {}).get("probability_1")
        )
        if target_winner is not None and scored_probability is not None:
            probability_targets.append(target_winner)
            probability_scores.append(scored_probability)
    metrics = {
        "parse_rate": len(parsed_rows) / len(rows) if rows else 0.0,
        "winner_accuracy": float(np.mean(winner_correct)) if winner_correct else 0.0,
        "winner_rows": float(len(winner_correct)),
        "total_points_mae": float(np.mean(point_errors)) if point_errors else 0.0,
        "total_points_rows": float(len(point_errors)),
    }
    if probability_scores:
        metrics |= _probability_metrics(probability_targets, probability_scores)
    return metrics


def _probability_metrics(y_true: list[int], probabilities: list[float]) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

    y_true_array = np.asarray(y_true, dtype=int)
    probability_array = np.asarray(probabilities, dtype=float)
    predictions = (probability_array >= 0.5).astype(int)
    metrics = {
        "winner_probability_rows": float(len(probability_array)),
        "winner_probability_accuracy": float(accuracy_score(y_true_array, predictions)),
        "winner_probability_log_loss": float(
            log_loss(y_true_array, probability_array, labels=[0, 1])
        ),
        "winner_probability_brier": float(
            brier_score_loss(y_true_array, probability_array)
        ),
    }
    if len(set(y_true_array.tolist())) > 1:
        metrics["winner_probability_roc_auc"] = float(
            roc_auc_score(y_true_array, probability_array)
        )
    else:
        metrics["winner_probability_roc_auc"] = 0.0
    return metrics


def _coerce_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Qwen LoRA adapter on chronological match-summary splits.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("data/research/corrected_path/qwen_lora_pilot_adapter"),
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=Path("data/research/corrected_path/qwen_match_summaries_validation.jsonl.gz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/research/corrected_path/qwen_lora_pilot_eval.json"),
    )
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--start-offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--existing-report",
        type=Path,
        default=None,
        help="Reuse an existing generation report and only append log-probability scores.",
    )
    parser.add_argument(
        "--score-winner-logprobs",
        action="store_true",
        help="Also score winner_is_player_a=0/1 with conditional log-probabilities.",
    )
    parser.add_argument(
        "--merge-scored-chunks",
        nargs="*",
        type=Path,
        default=None,
        help="Merge scored chunk reports into --existing-report and write --output.",
    )
    parser.add_argument(
        "--merge-scored-chunk-dir",
        type=Path,
        default=None,
        help="Merge all scored chunk JSON reports from this directory into --existing-report.",
    )
    parser.add_argument(
        "--score-chunk-dir",
        type=Path,
        default=None,
        help="Write resumable scored chunk reports into this directory.",
    )
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--max-chunks", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.merge_scored_chunks is not None or args.merge_scored_chunk_dir is not None:
        if args.existing_report is None:
            raise ValueError("Scored chunk merging requires --existing-report")
        chunk_paths = list(args.merge_scored_chunks or [])
        if args.merge_scored_chunk_dir is not None:
            chunk_paths.extend(scored_chunk_paths_from_dir(args.merge_scored_chunk_dir))
        report = merge_scored_reports(
            args.existing_report,
            chunk_paths,
            args.output,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))
        return
    if args.score_chunk_dir is not None:
        if args.existing_report is None:
            raise ValueError("--score-chunk-dir requires --existing-report")
        report = score_existing_report_chunks(
            args.adapter,
            args.examples,
            args.existing_report,
            args.score_chunk_dir,
            args.chunk_size,
            args.batch_size,
            args.start_offset,
            None if args.max_chunks <= 0 else args.max_chunks,
        )
        print(json.dumps(report, indent=2))
        return
    report = evaluate_qwen_adapter(
        args.adapter,
        args.examples,
        args.output,
        None if args.max_examples <= 0 else args.max_examples,
        args.start_offset,
        args.max_new_tokens,
        args.batch_size,
        args.score_winner_logprobs,
        args.existing_report,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
