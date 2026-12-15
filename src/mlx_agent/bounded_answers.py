"""Per-request budgets and finite token constraints for offline short answers."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from .answer_state import running_balances


REVIEW_THRESHOLD = 0.8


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
            raise ValueError("This mode requires choices or max_digits.")
        if mode in ("adaptive", "reasoned", "selective"):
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
    selective: bool = False
    review_suffix: tuple[int, ...] = ()
    balances: tuple[int, ...] = ()

    @property
    def final_limit(self):
        return self.constraint.limit if self.constraint else self.limit

    def check_context(self, context):
        # The two verdicts share a draft. Neither sees the other's tokens.
        cue = max(len(self.suffix), len(self.review_suffix))
        if not self.prompt or len(self.prompt) + self.draft_limit + cue + self.final_limit > context:
            raise ValueError("Prompt and answer must fit the model context.")

    def summary(self):
        if not self.draft_limit:
            return {"input_tokens": len(self.prompt), "limit": self.limit}
        if self.selective:
            calls = 3 if self.review_suffix else 2
            inputs = (calls * len(self.prompt) + (calls - 1) * self.draft_limit
                      + len(self.suffix) + len(self.review_suffix))
            return {"requests_max": calls, "limit": self.limit, "draft_limit": self.draft_limit,
                    "input_tokens_max": inputs, "state_steps": max(0, len(self.balances) - 1)}
        return {"requests": 2, "limit": self.limit, "draft_limit": self.draft_limit,
                "input_tokens_max": 2 * len(self.prompt) + self.draft_limit + len(self.suffix)}


def prepare(question, tokenizer, mode, ceiling):
    limit = question.budget(mode, ceiling)
    constraint = None
    draft_limit = 0
    suffix = ()
    selective = mode == "selective"
    review_suffix = ()
    balances = ()
    messages = [{"role": "user", "content": question.prompt}]
    if mode in ("constrained", "reasoned", "selective"):
        constraint = AnswerConstraint(question, tokenizer)
        if constraint.limit > limit:
            raise ValueError("Budget cannot fit every valid answer and its stop token.")
        if mode in ("reasoned", "selective"):
            draft_limit = limit - constraint.limit
            if not draft_limit:
                raise ValueError("Reserve at least one token for the draft.")
            instruction = ("Work out the question briefly. Include the relevant calculation or logic "
                           "and the result. The requested reply format applies to the final answer.")
            if selective:
                draft_limit = min(draft_limit, 80 if question.choices else 128)
                # Keep at least 16 draft tokens before reserving a review.
                if 16 + 2 * constraint.limit <= limit:
                    draft_limit = min(draft_limit, limit - 2 * constraint.limit)
                    review_suffix = tuple(tokenizer.encode(
                        "\n\nRecheck the question against the work above. Correct answer:\n",
                        add_special_tokens=False,
                    ))
                limit = draft_limit + (2 if review_suffix else 1) * constraint.limit
                balances = running_balances(question)
                if balances:
                    instruction += (" Check the initial count and the count after each cycle "
                                    "against this sequence (" + ", ".join(map(str, balances)) + ").")
            messages.insert(0, {"role": "system", "content": instruction})
            suffix = tuple(tokenizer.encode("\n\nFinal answer:\n", add_special_tokens=False))
        else:
            limit = constraint.limit
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    if tokenizer.has_thinking and tokenizer.rfind_think_start(prompt) > tokenizer.rfind_think_end(prompt):
        raise ValueError("Chat template left thinking enabled.")
    return AnswerPlan(prompt, limit, constraint, draft_limit, suffix, selective=selective,
                      review_suffix=review_suffix, balances=balances)


def _sample(model, tokenizer, prompt, limit, constraint, sampling, seed, key, *, measure=False):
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
    weakest = 1.0
    step = None
    for step in stream_generate(model, tokenizer, prompt, max_tokens=limit, sampler=sampler,
                                logits_processors=[constraint.processor()] if constraint else None):
        pieces.append(step.text)
        # MLX-LM supplies log probabilities after the grammar mask and before
        # sampling. A forced transition carries no information about the choice.
        if measure and len(constraint.allowed(tuple(tokens))) > 1:
            logp = step.logprobs[step.token].item()
            weakest = min(weakest, math.exp(min(0.0, logp)) if math.isfinite(logp) else 0.0)
        tokens.append(step.token)
    if step is None or step.finish_reason not in ("stop", "length"):
        raise ValueError("Generation ended without a final result.")
    if step.prompt_tokens != len(prompt) or step.generation_tokens != len(tokens) or len(tokens) > limit:
        raise ValueError("Generation token counts did not match the request.")
    return "".join(pieces), tokens, step.finish_reason == "length", weakest


def review_decision(first, confidence, second, review_confidence):
    """Only replace a weak answer on a stronger, high-confidence recheck."""
    if first == second:
        return first, "agreed"
    if confidence < REVIEW_THRESHOLD <= review_confidence:
        return second, "revised"
    return first, "unresolved"


def generate(model, tokenizer, question, prepared, sampling, seed):
    prompt = prepared.prompt
    draft = []
    extra = {}
    inputs = 0
    if prepared.draft_limit:
        _, draft, cut, _ = _sample(model, tokenizer, prompt, prepared.draft_limit, None,
                                   sampling, seed, "draft:" + question.id)
        # Continue in the same assistant turn. Never replay generated control tokens.
        special = set(tokenizer.all_special_ids) | set(tokenizer.eos_token_ids)
        end = next((i for i, token in enumerate(draft) if token in special), len(draft))
        inputs += len(prompt)
        continuation = [*prompt, *draft[:end]]
        prompt = [*continuation, *prepared.suffix]
        extra = {"requests": 2, "draft_tokens": len(draft), "draft_truncated": cut}

    answer, tokens, truncated, confidence = _sample(
        model, tokenizer, prompt, prepared.final_limit, prepared.constraint,
        sampling, seed, question.id, measure=prepared.selective,
    )
    if prepared.constraint and (truncated or not question.accepts(answer)):
        raise ValueError("Generation did not complete a valid constrained answer.")
    inputs += len(prompt)
    outputs = len(tokens) + len(draft)
    if prepared.selective:
        extra.update(first_confidence=confidence, review="not_needed",
                     state_steps=max(0, len(prepared.balances) - 1))
        if confidence < REVIEW_THRESHOLD or cut:
            if prepared.review_suffix:
                review_prompt = [*continuation, *prepared.review_suffix]
                second, reviewed, incomplete, score = _sample(
                    model, tokenizer, review_prompt, prepared.final_limit, prepared.constraint,
                    "greedy", seed, question.id, measure=True,
                )
                if incomplete or not question.accepts(second):
                    raise ValueError("Review did not complete a valid constrained answer.")
                inputs += len(review_prompt)
                outputs += len(reviewed)
                extra.update(requests=3, first_answer=answer, review_answer=second,
                             review_confidence=score)
                answer, extra["review"] = review_decision(answer, confidence, second, score)
            else:
                extra["review"] = "no_budget"
    return {"id": question.id, "answer": answer, "truncated": truncated,
            "input_tokens": inputs, "output_tokens": outputs, "limit": prepared.limit, **extra}
