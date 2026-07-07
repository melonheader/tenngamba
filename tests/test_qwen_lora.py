import gzip
import builtins

from src.qwen_lora import (
    _json_safe_metric,
    check_qwen_environment,
    format_chat_example,
    parse_args,
    prepare_qwen_lora_run,
    read_qwen_examples,
)


def test_prepare_qwen_lora_run_counts_rows_and_writes_manifest(tmp_path):
    data = tmp_path / "qwen.jsonl.gz"
    with gzip.open(data, "wt", encoding="utf-8") as handle:
        handle.write("{}\n{}\n")

    manifest = prepare_qwen_lora_run(data, tmp_path, max_examples=1)

    assert manifest["available_rows"] == 2
    assert manifest["planned_rows"] == 1
    assert manifest["primary_model"] == "Qwen/Qwen3-1.7B"
    assert "datasets" in manifest["required_optional_packages"]
    assert (tmp_path / "qwen_lora_run.json").exists()


def test_read_qwen_examples_respects_limit(tmp_path):
    data = tmp_path / "qwen.jsonl.gz"
    with gzip.open(data, "wt", encoding="utf-8") as handle:
        handle.write('{"messages": []}\n{"messages": []}\n')

    assert len(read_qwen_examples(data, limit=1)) == 1


def test_format_chat_example_falls_back_without_template():
    example = {"messages": [{"role": "user", "content": "hello"}]}
    text = format_chat_example(example, tokenizer=object())
    assert text == "user: hello"


def test_parse_train_args_accepts_bounded_smoke_controls(tmp_path):
    args = parse_args(
        [
            "train",
            "--manifest",
            str(tmp_path / "run.json"),
            "--model",
            "Qwen/Qwen3-0.6B",
            "--max-examples",
            "4",
            "--max-steps",
            "1",
            "--adapter-output-dir",
            str(tmp_path / "adapter"),
        ]
    )

    assert args.command == "train"
    assert args.model == "Qwen/Qwen3-0.6B"
    assert args.max_examples == 4
    assert args.max_steps == 1
    assert args.adapter_output_dir == tmp_path / "adapter"


def test_check_qwen_environment_reports_missing_packages(monkeypatch):
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "peft":
            raise ImportError("missing peft")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    status = check_qwen_environment()

    assert status["status"] == "missing_packages"
    assert status["packages"]["peft"]["available"] is False


def test_json_safe_metric_unboxes_numpy_like_values():
    class BoxedValue:
        def item(self):
            return 1.25

    assert _json_safe_metric(BoxedValue()) == 1.25
    assert _json_safe_metric("ok") == "ok"
