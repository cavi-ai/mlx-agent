"""Generate short JSONL answers with a local Qwen3 snapshot and thinking disabled."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlx_agent.answer_arithmetic import verify_arithmetic
from mlx_agent.bounded_answers import generate, prepare, read_questions
from mlx_agent.shared_prefix_cache import identity_here, supported


def run(args, questions):
    path = args.model_path.expanduser().resolve()
    if not (path / "config.json").is_file() or not any(path.glob("model*.safetensors")):
        raise ValueError("Supply a local MLX snapshot with config.json and model weights.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    if not supported(identity_here()):
        raise ValueError("Use the pinned MLX-LM runtime.")

    from mlx_lm.utils import load_config, load_model, load_tokenizer

    config = load_config(path)
    if config.get("model_type") != "qwen3" or config.get("model_file") is not None:
        raise ValueError("Expected a standard Qwen3 snapshot without custom model code.")
    context = config.get("max_position_embeddings")
    if type(context) is not int or context <= 0:
        raise ValueError("Expected a positive model context length.")
    tokenizer = load_tokenizer(
        path, tokenizer_config_extra={"trust_remote_code": False, "local_files_only": True},
        eos_token_ids=config.get("eos_token_id"),
    )
    batch = []
    for question in questions:
        prepared = prepare(question, tokenizer, args.mode, args.max_tokens)
        prepared.check_context(context)
        batch.append((question, prepared))

    if args.plan:
        for question, prepared in batch:
            print(json.dumps({"id": question.id, **prepared.summary()}))
        return

    model, _ = load_model(path, model_config={"model_file": None})
    for question, prepared in batch:
        result = generate(model, tokenizer, question, prepared, args.sampling, args.seed)
        if args.verify_arithmetic:
            result["model_answer"] = result["answer"]
            result["answer"], result["verification"] = verify_arithmetic(question, result["answer"])
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="local MLX snapshot directory")
    parser.add_argument("--mode", choices=("fixed", "adaptive", "constrained", "reasoned"), default="fixed")
    parser.add_argument("--verify-arithmetic", action="store_true",
                        help="check explicit integer expressions and retain the original model answer")
    parser.add_argument("--sampling", choices=("greedy", "qwen3"), default="greedy",
                        help="greedy or Qwen3 non-thinking sampling")
    parser.add_argument("--seed", type=int, default=42, help="base seed for sampling by question ID")
    parser.add_argument("--max-tokens", type=int, default=128, help="per-answer ceiling, 1–512")
    parser.add_argument("--plan", action="store_true", help="count tokens without loading weights")
    args = parser.parse_args()
    if args.verify_arithmetic and args.mode not in ("constrained", "reasoned"):
        parser.error("--verify-arithmetic requires --mode constrained or reasoned")
    try:
        questions = read_questions(iter(lambda: sys.stdin.readline(65537), ""))
        for question in questions:
            question.budget(args.mode, args.max_tokens)
        run(args, questions)
    except (ImportError, KeyError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
