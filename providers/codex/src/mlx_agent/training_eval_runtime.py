"""Optional MLX inference child; invoked only for reviewed local evaluations."""
import json
from pathlib import Path
import sys

def _format_prompt(tokenizer, text, plan):
    """Apply chat template for completion/chat datasets when the tokenizer supports one."""
    train_format = ((plan.get("dataset") or {}).get("formats") or {}).get("train.jsonl")
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if train_format not in ("completion", "chat") or not callable(apply_template) or not getattr(tokenizer, "chat_template", None):
        return text
    messages = [{"role": "user", "content": text}]
    try:
        return apply_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return apply_template(messages, tokenize=False, add_generation_prompt=True)


def _run_prompts(model, tokenizer, plan, generate, make_sampler, seed):
    prompts = plan["prompt_suite"]["prompts"] if "prompt_suite" in plan else [
        {"id": "prompt", "text": plan["prompt"], "max_tokens": plan["max_tokens"]}]
    samples = []
    for entry in prompts:
        seed(plan["seed"])
        prompt = _format_prompt(tokenizer, entry["text"], plan)
        text = generate(model, tokenizer, prompt=prompt, max_tokens=entry["max_tokens"],
                        sampler=make_sampler(temp=plan["temperature"]), verbose=False)
        samples.append({"id": entry["id"], "text": text})
    return samples


def _apply_adapter_in_place(model, adapter_path):
    from mlx_lm.tuner.utils import load_adapters

    return load_adapters(model, adapter_path)


def generate_outputs(plan, variant, load, generate, make_sampler, seed):
    if variant not in ("baseline", "adapter"):
        raise ValueError("Unknown evaluation variant.")
    model, tokenizer = load(plan["base_path"], adapter_path=plan["adapter_path"] if variant == "adapter" else None)
    samples = _run_prompts(model, tokenizer, plan, generate, make_sampler, seed)
    return {"samples": samples} if "prompt_suite" in plan else {"text": samples[0]["text"]}


def generate_paired_outputs(plan, load, generate, make_sampler, seed, apply_adapter=None):
    """Evaluate baseline and adapter in one process, loading base weights once when supported."""
    model, tokenizer = load(plan["base_path"], adapter_path=None)
    baseline_samples = _run_prompts(model, tokenizer, plan, generate, make_sampler, seed)
    single_load = True
    adapter_loader = apply_adapter if apply_adapter is not None else _apply_adapter_in_place
    try:
        adapted = adapter_loader(model, plan["adapter_path"])
        adapted_model = model if adapted is None else adapted
    except (ImportError, AttributeError, TypeError):
        if apply_adapter is not None:
            raise
        single_load = False
    if not single_load:
        # Leave the exception handler before reloading so the traceback releases the base.
        del model, tokenizer
        adapted_model, tokenizer = load(plan["base_path"], adapter_path=plan["adapter_path"])
    adapter_samples = _run_prompts(adapted_model, tokenizer, plan, generate, make_sampler, seed)
    if "prompt_suite" in plan:
        return {
            "baseline": baseline_samples,
            "adapter": adapter_samples,
            "single_load": single_load,
        }
    return {
        "baseline": baseline_samples[0]["text"],
        "adapter": adapter_samples[0]["text"],
        "single_load": single_load,
    }


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    variant = sys.argv[2]
    import mlx.core as mx
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    if variant == "both":
        outputs = generate_paired_outputs(plan, load, generate, make_sampler, mx.random.seed)
    else:
        outputs = generate_outputs(plan, variant, load, generate, make_sampler, mx.random.seed)
    Path(sys.argv[3]).write_text(json.dumps(outputs))

if __name__ == "__main__":
    main()
