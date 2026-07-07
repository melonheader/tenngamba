from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_qwen_prediction_features(
    validation_eval_path: Path,
    test_eval_path: Path,
    output_path: Path,
) -> dict[str, object]:
    frame = pd.concat(
        [
            eval_to_features(validation_eval_path, "validation"),
            eval_to_features(test_eval_path, "test"),
        ],
        ignore_index=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    metadata = {
        "name": "qwen_prediction_features",
        "path": str(output_path),
        "rows": int(len(frame)),
        "validation_eval_path": str(validation_eval_path),
        "test_eval_path": str(test_eval_path),
        "columns": list(frame.columns),
        "description": "Parsed Qwen LoRA validation/test predictions for calibrated fusion.",
    }
    (output_path.parent / "qwen_prediction_feature_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return metadata


def eval_to_features(eval_path: Path, split: str) -> pd.DataFrame:
    report = json.loads(eval_path.read_text())
    rows = []
    for row in report["predictions"]:
        prediction = row.get("prediction") or {}
        target = row.get("target") or {}
        winner_scores = row.get("winner_logprob_scores") or {}
        rows.append(
            {
                "match_id": row.get("match_id"),
                "qwen_split": split,
                "qwen_parse_ok": row.get("prediction") is not None,
                "qwen_pred_winner_is_a": _number_or_none(
                    prediction.get("winner_is_player_a")
                ),
                "qwen_pred_total_points": _number_or_none(
                    prediction.get("total_points")
                ),
                "qwen_target_winner_is_a": _number_or_none(
                    target.get("winner_is_player_a")
                ),
                "qwen_target_total_points": _number_or_none(target.get("total_points")),
                "qwen_winner_logprob_0": _number_or_none(winner_scores.get("logprob_0")),
                "qwen_winner_logprob_1": _number_or_none(winner_scores.get("logprob_1")),
                "qwen_winner_logprob_margin": _number_or_none(
                    winner_scores.get("margin_1_minus_0")
                ),
                "qwen_winner_probability": _number_or_none(
                    winner_scores.get("probability_1")
                ),
            }
        )
    return pd.DataFrame(rows)


def _number_or_none(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build fusion features from Qwen LoRA evaluation reports.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--validation-eval",
        type=Path,
        default=Path(
            "data/research/corrected_path/qwen_lora_fallback_full_validation_eval.json"
        ),
    )
    parser.add_argument(
        "--test-eval",
        type=Path,
        default=Path("data/research/corrected_path/qwen_lora_fallback_full_test_eval.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/research/corrected_path/qwen_prediction_features.parquet"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    metadata = build_qwen_prediction_features(
        args.validation_eval, args.test_eval, args.output
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
