"""Generate short JSONL answers with a local Qwen3 snapshot and thinking disabled."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlx_agent.answer_arithmetic import explicit_result, verify_arithmetic
from mlx_agent.answer_choices import semantic_choice, verified_choice
from mlx_agent.answer_state import running_balances
from mlx_agent.bounded_answers import generate, prepare, read_questions
from mlx_agent.shared_prefix_cache import identity_here, supported


def prepare_model(args, questions):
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
    batch = {}
    for question in questions:
        prepared = prepare(question, tokenizer, args.mode, args.max_tokens)
        prepared.check_context(context)
        batch[question.id] = prepared
    model = None if args.plan else load_model(path, model_config={"model_file": None})[0]
    return model, tokenizer, batch


def run(args, questions):
    calculated = {}
    verifying = args.verify_arithmetic or args.verify_counts or args.verify_choices
    if args.mode == "selective" and verifying:
        for q in questions:
            if q.choices:
                if args.verify_choices and (value := verified_choice(q)) is not None:
                    calculated[q.id] = (value, "deduced", 0)
            elif args.verify_arithmetic and (value := explicit_result(q)) is not None:
                calculated[q.id] = (value, "calculated", 0)
            elif args.verify_counts and (balances := running_balances(q)):
                calculated[q.id] = (str(balances[-1]), "counted", len(balances) - 1)
    remaining = []
    relations = {}
    for question in questions:
        if question.id in calculated:
            continue
        if (args.semantic_choices or args.verify_choices) and (relation := semantic_choice(question)):
            relations[question.id] = relation
            if not args.semantic_choices:
                calculated[question.id] = (relation.proof, "deduced", 0)
                continue
            # Keep the original ID, sampling seed and complete answer constraint.
            question = replace(question, prompt=relation.prompt)
        remaining.append(question)
    if remaining:
        model, tokenizer, batch = prepare_model(args, remaining)
    for question in questions:
        key = question.id
        if key in calculated:
            value, verification, steps = calculated[key]
            if args.plan:
                result = {"id": key, "requests_max": 0, "input_tokens_max": 0, "limit": 0}
            else:
                result = {"id": key, "answer": value, "model_answer": "",
                          "verification": verification, "requests": 0, "truncated": False,
                          "input_tokens": 0, "output_tokens": 0, "limit": 0}
            if steps:
                result["state_steps"] = steps
        elif args.plan:
            result = {"id": key, **batch[key].summary()}
        else:
            result = generate(model, tokenizer, question, batch[key], args.sampling, args.seed)
            if verifying or args.semantic_choices:
                result["model_answer"] = result["answer"]
                result["verification"] = "unchecked"
                if args.verify_choices and key in relations:
                    result["answer"], result["verification"] = relations[key].check(result["answer"])
                elif args.verify_arithmetic:
                    result["answer"], result["verification"] = verify_arithmetic(question, result["answer"])
        if key in relations:
            result["choice_relation"] = relations[key].kind
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True, help="local MLX snapshot directory")
    parser.add_argument("--mode", choices=("fixed", "adaptive", "constrained", "reasoned", "selective"),
                        default="fixed")
    parser.add_argument("--verify-arithmetic", action="store_true",
                        help="check explicit integer expressions and retain the original model answer")
    parser.add_argument("--verify-counts", action="store_true",
                        help="calculate supported repeated counts directly in selective mode")
    parser.add_argument("--verify-choices", action="store_true",
                        help="deduce explicit choices directly or check predictions with --semantic-choices")
    parser.add_argument("--semantic-choices", action="store_true",
                        help="present named facts without an ordered answer list in selective mode")
    parser.add_argument("--sampling", choices=("greedy", "qwen3"), default="greedy",
                        help="greedy or Qwen3 non-thinking sampling")
    parser.add_argument("--seed", type=int, default=42, help="base seed for sampling by question ID")
    parser.add_argument("--max-tokens", type=int, default=128, help="per-answer ceiling, 1–512")
    parser.add_argument("--plan", action="store_true", help="count tokens without loading weights")
    args = parser.parse_args()
    if args.semantic_choices and args.mode != "selective":
        parser.error("--semantic-choices requires --mode selective")
    if args.verify_choices and args.mode != "selective":
        parser.error("--verify-choices requires --mode selective")
    if args.verify_counts and args.mode != "selective":
        parser.error("--verify-counts requires --mode selective")
    if args.verify_arithmetic and args.mode not in ("constrained", "reasoned", "selective"):
        parser.error("--verify-arithmetic requires --mode constrained, reasoned or selective")
    try:
        questions = read_questions(iter(lambda: sys.stdin.readline(65537), ""))
        for question in questions:
            question.budget(args.mode, args.max_tokens)
        run(args, questions)
    except (ImportError, KeyError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
