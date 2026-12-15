"""Per-request budgets and finite token constraints for offline short answers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    id: str
    prompt: str
    choices: tuple[str, ...] = ()
    max_digits: int = 0

    def budget(self, mode, ceiling):
        if type(ceiling) is not int or not 1 <= ceiling <= 512:
            raise ValueError("Expected a token ceiling from 1 to 512.")
        if mode == "fixed":
            return ceiling
        if not self.choices and not self.max_digits:
            raise ValueError("Adaptive, constrained and reasoned runs require choices or max_digits.")
        if mode in ("adaptive", "reasoned"):
            return min(ceiling, 128 if self.choices else 256)
        if mode != "constrained":
            raise ValueError("Unknown answer mode.")
        return ceiling

    def accepts(self, text):
        if self.choices:
            return text in self.choices
        return (0 < len(text) <= self.max_digits and text.isascii() and text.isdigit()
                and (text == "0" or not text.startswith("0")))


def read_questions(lines):
    """Validate the whole input before loading weights. Never accept answer keys."""
    def unique_fields(pairs):
        row = dict(pairs)
        if len(row) != len(pairs):
            raise ValueError("Repeated question field.")
        return row

    questions = {}
    for number, line in enumerate(lines, 1):
        if number > 1024 or len(line) > 65536:
            raise ValueError("Expected at most 1024 rows of up to 65536 characters each.")
        row = json.loads(line, object_pairs_hook=unique_fields)
        if not isinstance(row, dict) or set(row) - {"id", "prompt", "choices", "max_digits"}:
            raise ValueError(f"Unexpected fields on line {number}.")
        key, prompt = row.get("id"), row.get("prompt")
        if (not isinstance(key, str) or not key.strip() or len(key) > 256 or key in questions
                or not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError(f"Expected a unique ID and nonempty prompt on line {number}.")
        options, digits = row.get("choices", []), row.get("max_digits", 0)
        if "choices" in row and (
                "max_digits" in row or not isinstance(options, list) or not 2 <= len(options) <= 64
                or any(not isinstance(s, str) or not s or s != s.strip() or len(s) > 128 for s in options)
                or len(set(options)) != len(options)):
            raise ValueError(f"Expected 2–64 distinct choices without max_digits on line {number}.")
        if "max_digits" in row and (type(digits) is not int or not 1 <= digits <= 12):
            raise ValueError(f"Expected max_digits from 1 to 12 on line {number}.")
        questions[key] = Question(key, prompt, tuple(options), digits)
    if not questions:
        raise ValueError("No questions supplied.")
    return list(questions.values())


class AnswerConstraint:
    """Only complete alternatives or canonical unsigned integers may end a reply."""

    def __init__(self, question, tokenizer):
        self.eos = tokenizer.eos_token_id
        special = set(tokenizer.all_special_ids) | set(tokenizer.eos_token_ids)
        if self.eos is None or self.eos not in tokenizer.eos_token_ids:
            raise ValueError("Tokenizer requires an end-of-sequence token.")

        def encode(text):
            ids = tuple(tokenizer.encode(text, add_special_tokens=False))
            if not ids or special.intersection(ids) or tokenizer.decode(list(ids)) != text:
                raise ValueError("Answer must round-trip without special tokens.")
            return ids

        self.digits = ()
        self.trie = {}
        if question.choices:
            paths = [encode(s) for s in question.choices]
            self.limit = max(map(len, paths)) + 1
            for path in paths:
                node = self.trie
                for token in path:
                    node = node.setdefault(token, {})
                node[self.eos] = None
        else:
            paths = [encode(str(i)) for i in range(10)]
            if not question.max_digits or any(len(p) != 1 for p in paths):
                raise ValueError("Integer answers require one token per digit and a digit limit.")
            self.digits = tuple(p[0] for p in paths)
            self.limit = question.max_digits + 1

    def allowed(self, prefix):
        if self.digits:
            if not prefix:
                return self.digits
            if (len(prefix) >= self.limit or any(t not in self.digits for t in prefix)
                    or (len(prefix) > 1 and prefix[0] == self.digits[0])):
                raise ValueError("Invalid integer prefix.")
            if prefix[0] == self.digits[0] or len(prefix) == self.limit - 1:
                return (self.eos,)
            return (*self.digits, self.eos)
        node = self.trie
        for token in prefix:
            node = node.get(token)
            if node is None:
                raise ValueError("Invalid choice prefix.")
        return tuple(sorted(node))

    def processor(self):
        """MLX-LM starts with the unprocessed prompt tail and looks one token ahead."""
        import mlx.core as mx

        start = None

        def mask(tokens, logits):
            nonlocal start
            if start is None:
                start = tokens.size
            prefix = tuple(tokens[start:].tolist())
            if prefix and prefix[-1] == self.eos:
                return logits
            indices = mx.array(self.allowed(prefix))
            masked = mx.full_like(logits, -float("inf"))
            masked[:, indices] = logits[:, indices]
            return masked

        return mask


@dataclass(frozen=True)
class AnswerPlan:
    prompt: list[int]
    limit: int
    constraint: AnswerConstraint | None
    draft_limit: int = 0
    suffix: tuple[int, ...] = ()

    def check_context(self, context):
        # The second call continues the first prompt, draft and final-answer cue.
        if not self.prompt or len(self.prompt) + self.limit + len(self.suffix) > context:
            raise ValueError("Prompt and answer must fit the model context.")

    def summary(self):
        if not self.draft_limit:
            return {"input_tokens": len(self.prompt), "limit": self.limit}
        return {"requests": 2, "limit": self.limit, "draft_limit": self.draft_limit,
                "input_tokens_max": 2 * len(self.prompt) + self.draft_limit + len(self.suffix)}


def prepare(question, tokenizer, mode, ceiling):
    limit = question.budget(mode, ceiling)
    constraint = None
    draft_limit = 0
    suffix = ()
    messages = [{"role": "user", "content": question.prompt}]
    if mode in ("constrained", "reasoned"):
        constraint = AnswerConstraint(question, tokenizer)
        if constraint.limit > limit:
            raise ValueError("Budget cannot fit every valid answer and its stop token.")
        if mode == "reasoned":
            draft_limit = limit - constraint.limit
            if not draft_limit:
                raise ValueError("Reserve at least one token for the draft.")
            messages.insert(0, {"role": "system", "content": (
                "Work out the question briefly. Include the relevant calculation or logic "
                "and the result. The requested reply format applies to the final answer."
            )})
            suffix = tuple(tokenizer.encode("\n\nFinal answer:\n", add_special_tokens=False))
        else:
            limit = constraint.limit
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    if tokenizer.has_thinking and tokenizer.rfind_think_start(prompt) > tokenizer.rfind_think_end(prompt):
        raise ValueError("Chat template left thinking enabled.")
    return AnswerPlan(prompt, limit, constraint, draft_limit, suffix)


def _sample(model, tokenizer, prompt, limit, constraint, sampling, seed, key):
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    if sampling == "qwen3":
        # A question gets the same random stream regardless of input order.
        digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        mx.random.seed(int.from_bytes(digest[:4], "big"))
        sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20, min_p=0.0)
    elif sampling == "greedy":
        sampler = make_sampler(temp=0.0)
    else:
        raise ValueError("Unknown sampling policy.")
    pieces, tokens = [], []
    step = None
    for step in stream_generate(model, tokenizer, prompt, max_tokens=limit, sampler=sampler,
                                logits_processors=[constraint.processor()] if constraint else None):
        pieces.append(step.text)
        tokens.append(step.token)
    if step is None or step.finish_reason not in ("stop", "length"):
        raise ValueError("Generation ended without a final result.")
    if step.prompt_tokens != len(prompt) or step.generation_tokens != len(tokens) or len(tokens) > limit:
        raise ValueError("Generation token counts did not match the request.")
    return "".join(pieces), tokens, step.finish_reason == "length"


def generate(model, tokenizer, question, prepared, sampling, seed):
    prompt = prepared.prompt
    draft = []
    extra = {}
    if prepared.draft_limit:
        _, draft, cut = _sample(model, tokenizer, prompt, prepared.draft_limit, None,
                                sampling, seed, "draft:" + question.id)
        # Continue in the same assistant turn. Never replay generated control tokens.
        special = set(tokenizer.all_special_ids) | set(tokenizer.eos_token_ids)
        end = next((i for i, token in enumerate(draft) if token in special), len(draft))
        prompt = [*prompt, *draft[:end], *prepared.suffix]
        extra = {"requests": 2, "draft_tokens": len(draft), "draft_truncated": cut}

    answer, tokens, truncated = _sample(
        model, tokenizer, prompt, prepared.limit - prepared.draft_limit, prepared.constraint,
        sampling, seed, question.id,
    )
    if prepared.constraint and (truncated or not question.accepts(answer)):
        raise ValueError("Generation did not complete a valid constrained answer.")
    return {"id": question.id, "answer": answer, "truncated": truncated,
            "input_tokens": len(prompt) + (len(prepared.prompt) if prepared.draft_limit else 0),
            "output_tokens": len(tokens) + len(draft), "limit": prepared.limit, **extra}
