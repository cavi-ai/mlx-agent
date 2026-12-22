# Bench

Bench measures a model already served by a running local runtime. One warm-up plus N timed streaming runs report first-content latency and available token rates. The timeout covers the warm-up and all timed runs; warm-up results are excluded from statistics.

```bash
python3 scripts/mlx-agent bench run --runtime mlx_lm
python3 scripts/mlx-agent bench run --runtime mlx_lm --repo <repo>
python3 scripts/mlx-agent bench run --repo <repo> --runtime ollama --runs 5 --json
python3 scripts/mlx-agent bench aggregate --exports ./bench-exports --out ./aggregate.json
```

For MLX-LM, the default benchmark model is
[`mlx-community/Qwen3-0.6B-4bit`](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit).
Bench checks the runtime inventory first. If the model is missing, pass
`--repo` with the ID of a served model. Other runtimes require `--repo`.

## Check answer quality separately

From a source checkout, export the same 32 questions for each model. The
export contains only IDs and prompts. It covers arithmetic, reading, logic
and formatting with eight questions each.

```bash
python3 scripts/answer_quality.py --prompts > prompts.jsonl
```

Send each prompt as a separate user message in a fresh conversation. Keep
the generation settings and output budget consistent. For each ID, record
the complete reply as a string in a JSON Lines file. Keep empty responses
as empty strings so they count as misses. Each line has this shape.

```json
{"id":"arithmetic-01","answer":"<model reply>","truncated":false}
```

```bash
python3 scripts/answer_quality.py --score < answers.jsonl
```

Use the separate 80-question reasoning suite to check a change after tuning
on the short suite. Keep the same suite for export and scoring. For a
reproducible Qwen3 baseline, turn thinking off in the chat template, use
greedy decoding and cap each reply at 128 tokens.

```bash
python3 scripts/answer_quality.py --suite reasoning --prompts > reasoning-prompts.jsonl
python3 scripts/answer_quality.py --suite reasoning --score < reasoning-answers.jsonl
```

Set the optional `truncated` flag to `true` when generation stopped at the
length limit. These IDs appear in `truncated_ids` and count as misses in both
scores. Omitted flags default to `false`. The scorer joins by ID and rejects
missing, duplicate or unknown IDs.

The top-level totals, categories and missed IDs use exact matches after
trimming outer whitespace. The `content` section scores the answer value
separately. It accepts a standalone value or a final value introduced by
`Answer:`, `Final answer:` or `The answer is`. A bold label and a line break
after the label are allowed. A simple LaTeX box around a value is allowed.
The scorer ignores letter case, a trailing period and one pair
of double quotes, backticks or Markdown bold markers. The scorer never
searches the explanation for a matching word or number.

For an expected value of `NO`, a reply of `No.` earns content credit only.
Use `content_only_ids` to inspect these differences. An unlabeled sentence
can still miss both scores even when its reasoning is sound. Review the
original replies before drawing conclusions about reasoning. Compare output
consistency between schedules separately from accuracy.

### Generate bounded answers offline

Run `scripts/generate_answers.py` from a checkout with MLX-LM 0.31.3,
MLX and MLX Metal 0.32.0 and a local MLX Qwen3 snapshot. Set `MODEL_PATH`
to the snapshot directory. The command disables thinking, reads JSONL from
stdin and writes one result per line. It runs independently of the gateway.

```bash
python3 scripts/answer_quality.py --suite reasoning --prompts --with-formats > questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode constrained --plan < questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode constrained --sampling qwen3 < questions.jsonl > answers.jsonl
python3 scripts/answer_quality.py --suite reasoning --score < answers.jsonl
```

Each input needs a unique string `id` and a nonempty `prompt`. Every mode
except `fixed` also needs one answer format. The holdout exporters derive
alternatives from the question. Keep scoring keys out of the input.

```json
{"id":"route","prompt":"Pick north or south.","choices":["north","south"]}
{"id":"count","prompt":"How many hours in a day?","max_digits":2}
```

| Mode | Per-answer limit |
|---|---|
| `fixed` (default) | `--max-tokens` (default 128, range 1–512) |
| `adaptive` | Up to 128 tokens for choices or 256 for integers, capped by `--max-tokens` |
| `constrained` | Longest allowed answer plus one stop token. Rejects an insufficient ceiling before generation |
| `reasoned` | Adaptive budget shared by a draft and a constrained final answer |
| `selective` | Adaptive budget shared by a shorter draft, a constrained answer and an optional review |

Use `--mode adaptive --max-tokens 256` to allow the full integer budget.
The `constrained`, `reasoned` and `selective` modes restrict the final answer. Supply 2–64 distinct
choices or a digit limit from 1 to 12 for an unsigned integer without leading
zeros. A valid format can still contain the wrong answer.

The default sampler is greedy. `--sampling qwen3` uses
[Qwen3 non-thinking settings](https://huggingface.co/Qwen/Qwen3-0.6B)
with temperature 0.7, top-p 0.8, top-k 20 and min-p 0. The sampler combines
`--seed` (default 42) with each ID so reordering rows preserves the seed.
`--plan` reports IDs, input tokens and limits without loading weights.
Generation adds the answer, truncation flag and output token count including
any stop token. Score the same IDs and prompts for each comparison.

### Check reasoning and arithmetic separately

The verification suite has 32 explicit calculations, 32 word problems and
32 multiple-choice questions. Compare the original prediction with the
checked answer from the same run.

```bash
python3 scripts/answer_quality.py --suite verification --prompts --with-formats > questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode reasoned --max-tokens 256 --plan < questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode reasoned --max-tokens 256 --sampling qwen3 --verify-arithmetic < questions.jsonl > answers.jsonl
python3 scripts/answer_quality.py --suite verification --score --model-only < answers.jsonl
python3 scripts/answer_quality.py --suite verification --score < answers.jsonl
```

`reasoned` uses two model requests. The first drafts a solution. The second
continues from that draft with the final answer constrained to the requested
format. The command reserves the longest valid answer and a stop token before
allocating the draft. Both stages must fit, with at least one token for the draft.
The plan reports `input_tokens_max` because the draft length is unknown.
Actual `input_tokens` and `output_tokens` include both requests.
`draft_tokens` and `draft_truncated` describe the first stage without exposing
draft text. Only the final generation sets `truncated`.

For `constrained` and `reasoned`, `--verify-arithmetic` preserves
`model_answer` and checks the entire question independently of the generated
text. For example, `Calculate (12 + 3) * 4.` has the checked answer `60`.
The checker accepts unsigned decimal operands, parentheses, `+`, `-`, `*`
and exact `/`. It accepts a bare expression or one introduced by `Calculate`,
`Compute`, `Evaluate` or `What is`, optionally followed by `Reply with one integer.`

The `verification` field is `matched` for agreement or `corrected` when
the calculation replaces the prediction. For choices, prose, unsupported
expressions or results outside the requested format, `unchecked` preserves
the prediction. Compare category scores to see which gains came from the
checker. `--model-only` requires a `model_answer` on every row.

### Spend fewer tokens with selective reasoning

The `selection` suite has 12 questions each on calculations, repeated
changes, other word problems and choices. Compare both modes on the same IDs.

```bash
python3 scripts/answer_quality.py --suite selection --prompts --with-formats > questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode reasoned --max-tokens 256 --sampling qwen3 --verify-arithmetic < questions.jsonl > reasoned.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --max-tokens 256 --sampling qwen3 --verify-arithmetic --verify-counts < questions.jsonl > selective.jsonl
python3 scripts/answer_quality.py --suite selection --score < reasoned.jsonl
python3 scripts/answer_quality.py --suite selection --score < selective.jsonl
```

In `selective` mode, `--verify-arithmetic` solves supported explicit calculations
before generation. These rows have `verification` set to `calculated`, zero model
requests and an empty `model_answer`. The model-only denominator excludes these rows.
An all-calculation batch can skip loading the tokenizer and weights. Omit
all verification options to get a model answer for every question.

For model requests the draft is capped at 80 tokens for choices or 128 for
integers. A review slot is reserved only when two complete answers and at
least 16 draft tokens fit. Use `--plan` to see `requests_max`,
`input_tokens_max` and the combined output `limit`. Actual counts include
every pass.

The separate `--verify-counts` option evaluates a narrow form of repeated
counting in selective mode. For example, `A bin holds 12 tokens. Each round
3 tokens are removed and 1 is added. How many tokens remain after 2 rounds?`
returns 8 with `verification` set to `counted`, `state_steps` set to 2 and an
empty model prediction. Use one stock, two ordered changes per cycle, matching
units and up to 32 cycles. Unsupported wording, an overdraw at any step or
a result outside the answer format falls back to model generation.

`first_confidence` is the lowest probability assigned to a selected token
where the output format allowed more than one token. This score depends
on the allowed alternatives and cannot establish correctness. Below 0.8,
or after a truncated draft, the model can read the same draft again with a
different cue and greedy decoding. The reviewer does not see the first answer.
The original prediction stays in place even if the reviewer is more confident.
Compare `first_answer`, `review_answer` and `review_confidence` when a review
runs. The `review` field records `agreed`, `unresolved`,
`not_needed` or `no_budget`.

### Verify multiple-choice answers

Use `--verify-choices` with `--mode selective` for questions that state all
the facts and end with a list matching the `choices` field. For example,
the clues below force blue into the last position.

```json
{"id":"tiles","prompt":"The red tile is above the blue tile. The red tile is above the white tile. The white tile is not third from the top. What is the lowest tile? Reply with one of blue, white, red.","choices":["blue","white","red"]}
```

The verifier accepts 2–8 distinct single-word labels using English letters
and up to 4,096 characters per prompt. It recognizes the following forms
and the named relations in the next section.

| Question | Check |
|---|---|
| Which tile is second from the top? | Combine relative positions and excluded ranks along one axis. Every complete order must give the same answer at the requested position. |
| Which bag has the second fewest coins? | Require one nonnegative integer per bag, matching units and no ties. A heading or the first count in a list can supply a shared unit. |
| Who held the key immediately before Jo? | Follow an explicit chain such as "The key travels from Fay to Jo, then to Max." Each holder must occur once and steps must stay within the chain. |

A proved answer has `verification` set to `deduced`, zero requests and an
empty `model_answer`. An ambiguous rank, inconsistent facts or unfamiliar
wording sends the original question to the model with `verification` set to
`unchecked`. A fully solved batch skips loading the model.

The `choices` suite has 16 questions per form and 16 other questions.
Compare a model run with the verified run on identical prompts.

```bash
python3 scripts/answer_quality.py --suite choices --prompts --with-formats > questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 < questions.jsonl > baseline.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 --verify-choices < questions.jsonl > verified.jsonl
python3 scripts/answer_quality.py --suite choices --score < baseline.jsonl
python3 scripts/answer_quality.py --suite choices --score < verified.jsonl
```

To check sensitivity to option order, add `--rotate-choices` to the export
and repeat both runs. This moves the first option to the end, preserving
the question ID, sampling seed and correct label. Compare answers by ID
and score each order separately. Use the baseline for model accuracy.
`--model-only` scores observed, nontruncated predictions. The `attribution` report lists unobserved IDs, verification labels, and changed answers.

For generated rows with request counts, `coverage.model_on_attempts` scores
only questions that reached the model. `solver_only` counts questions with
no calls. Missing counts remain unknown. Use a separate model run covering
every ID to measure gains, losses and requests saved.

```bash
python3 scripts/answer_quality.py --suite choices --score --baseline baseline.jsonl < verified.jsonl
```

With `--compare-variants`, pass three baseline files in wording order.
Each variant reports its own paired results and category totals.

### Measure the effect of semantic prompts

With `--verify-choices` alone, the CLI returns a proven answer directly.
Add `--semantic-choices` to measure how the model handles the same facts.
In selective mode this presents named facts without
the trailing list of answer options. The model still chooses from the full
set of labels. For example, the question below becomes a table of unsorted
counts and a request to rank them from largest to smallest.

```json
{"id":"points","prompt":"Bea scored 18 points. Leo scored 25 points. Max scored 12 points. Who scored the second most points? Reply with one of Max, Leo, Bea.","choices":["Max","Leo","Bea"]}
```

Both `--plan` and the answer record include `choice_relation` for
recognized named facts. The plan accounts for the actual prompt sent to the model.

| Relation | Required evidence |
|---|---|
| `quantity` | Counts or comparisons for the same action, unit and time window that determine one rank |
| `duration` | Times for the same activities and an explicit request for their total, including rest when specified |
| `cost` | Amounts or relative prices for the same object or payment action that determine one rank |
| `event` | Before or after comparisons that force the requested position |
| `measurement` | Distinct measurements on one scale, optionally combined with comparisons that force a rank |
| `comparison` | Relative clues about speed, height, age or weight that force the requested rank |
| `transfer` | A continuous chain with each person appearing once and a named sender, receiver or reference holder |
| `exclusion` | One possible holder or eligible candidate after every other person is explicitly ruled out |

Use 2–8 single-word names and the same labels in the question and the
response format. Incomplete, inconsistent or unsupported facts keep the
original prompt. Adding `--verify-choices` checks each semantic prediction
against the facts. The result retains `model_answer` and sets `verification`
to `matched` or `corrected`. The separate zero-request deductions described
above still run first. Without a check, the prediction stays `unchecked`.

The `semantic` suite includes 64 questions with four options each.
Score the model and the checked answer separately.

```bash
python3 scripts/answer_quality.py --suite semantic --prompts --with-formats > questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 < questions.jsonl > baseline.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 --verify-choices < questions.jsonl > direct.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 --verify-choices --semantic-choices < questions.jsonl > semantic.jsonl
python3 scripts/answer_quality.py --suite semantic --score < baseline.jsonl
python3 scripts/answer_quality.py --suite semantic --score < direct.jsonl
python3 scripts/answer_quality.py --suite semantic --score --model-only < semantic.jsonl
python3 scripts/answer_quality.py --suite semantic --score < semantic.jsonl
```

Repeat with `--rotate-choices` on the export command to compare answers
by ID after moving the first option to the end.

### Combine measurements and comparisons

Use `--suite constraints` in the export and scoring commands above for 80
questions with three to five options. Each of the five groups has 16
questions covering measurements, comparisons, handoffs, eligibility or
other wording. The last group also includes counts, combined activity
times and prices.

```json
{"id":"height","prompt":"Mae is 2 meters tall. Ben is 175 centimeters tall. Ari is taller than Mae. Who is second tallest? Reply with one of Mae, Ari, Ben.","choices":["Mae","Ari","Ben"]}
```

Here Mae is taller than Ben after conversion to centimeters. Ari is taller
than Mae, so Mae must be second. If Ari were only known to be taller than
Ben, either Ari or Mae could be second. The CLI would keep the original
question for the model.

Use positive whole numbers for elapsed time (milliseconds through hours),
height (centimeters or meters), age (years) or weight (grams or kilograms).
Shorter times rank faster. Equal measurements, cycles and mixed scales
disable the deduction. Handoff questions can ask who held an object a
given number of steps before or after someone. Steps must stay within
the recorded chain. Eligibility questions must name the entire pool and
ask about the same action as the selection rule.

### Compare counts, combined times and prices

```json
{"id":"laps","prompt":"Ada ran 5 laps. Bo ran fewer laps than Ada. Lea ran 8 laps. Who ran the second most laps? Reply with one of Ada, Lea, Bo.","choices":["Ada","Lea","Bo"]}
{"id":"time","prompt":"Ada spent 1 minute walking and 5 seconds waiting. Bo spent 20 seconds waiting and 40 seconds walking. Who spent the least time walking and waiting combined? Reply with one of Bo, Ada.","choices":["Bo","Ada"]}
{"id":"price","prompt":"Ada paid 99 cents. Bo paid $1.05. Lea paid more than Bo. Who paid the most? Reply with one of Bo, Lea, Ada.","choices":["Bo","Lea","Ada"]}
```

Ada ranks second with five laps. Bo spent 60 seconds in total and Lea
paid more than 105 cents. Counts must refer to the
same action and unit, such as laps run or pages read. For a total, name
each activity once per person. The order can vary. The verifier converts
the terms to a common unit and adds them. With `--semantic-choices` the
model sees the individual terms and performs its own addition.

Use whole dollars, whole cents or dollar amounts such as `$1.05`.
The verifier checks prices in cents. If the comparisons leave no room
for a whole count or cent, the original question goes to the model.

The `totals` suite has 16 questions each on counts, relative quantities,
combined durations, prices and alternate wording. Compare both answer
paths on the same questions. Add `--rotate-choices` to the export command
for a second pass with the same IDs.

```bash
python3 scripts/answer_quality.py --suite totals --prompts --with-formats > questions.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 --verify-choices < questions.jsonl > direct.jsonl
python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 --verify-choices --semantic-choices < questions.jsonl > checked.jsonl
python3 scripts/answer_quality.py --suite totals --score < direct.jsonl
python3 scripts/answer_quality.py --suite totals --score --model-only < checked.jsonl
python3 scripts/answer_quality.py --suite totals --score < checked.jsonl
```

### Check whether an answer changes with the wording

The verifier recognizes equivalent phrases for receipts, bills, invoices,
fares, fees and tickets. It can also add an activity and a rest period
when the question explicitly includes rest. For puzzles, riddles and
problems, it treats finishing, completing and solving as equivalent.
If a question specifies a time window such as “before noon”, every
count must have that same window. Changing one to “after noon” sends
the original question to the model.

The `wording` suite has 32 scenarios with three phrasings each. Each
export keeps the same IDs and option order so the sampling seed for a
scenario stays fixed. Run each export separately using the same settings.

```bash
for variant in 1 2 3; do
  python3 scripts/answer_quality.py --suite wording --prompts --with-formats --variant "$variant" > "questions-$variant.jsonl"
  python3 scripts/generate_answers.py --model-path "$MODEL_PATH" --mode selective --sampling qwen3 --verify-choices < "questions-$variant.jsonl" > "answers-$variant.jsonl"
done
python3 scripts/answer_quality.py --suite wording --score --compare-variants answers-2.jsonl answers-3.jsonl < answers-1.jsonl
```

The report scores 96 answers and groups the 32 scenarios by exact label.
`all_correct` counts scenarios with three correct answers. `consistent_wrong`
means the same wrong label appeared three times. `changed` means the labels
differed. Any blank, invalid or truncated prediction makes a scenario
`incomplete`. A missing or duplicate ID rejects the comparison.

For model predictions, add `--semantic-choices` when generating each file
and `--model-only` when scoring. To isolate option order, repeat all three
exports with `--rotate-choices` and score the rotated files separately.

### Check whether a fact determines the answer

Use `--suite context` in the export and scoring commands above for 40 new
scenarios with three phrasings each. The verifier matches “the fee for
Mae” to “Mae's fee” on either side of a comparison. It also recognizes
“a total of 3 puzzles” within a shared time window and “followed by
2 minutes of rest” when the question includes rest.

Each scenario has a second version of one fact that changes the correct
answer. For example, knowing that Mae and Ben both paid more than Ari
settles who paid least. To decide who paid most, the verifier also needs
to know how Mae's payment compares with Ben's.

Run the following check from the repository root without loading a model.
It checks both answers and then removes the deciding fact. Neither choice
verifier may deduce an answer from the remaining facts. During normal
generation, unresolved questions still go to the model. Exported prompts
omit the replacement fact and both answer keys.

```bash
PYTHONPATH=src python3 -m unittest tests.unit.test_answer_choices.SemanticChoiceTests.test_removing_a_deciding_fact_withholds_the_proof_for_both_completions
```

The `facts` suite tests questions that mix wording within one prompt. For a paired run, export both prompt sets with `--with-formats`; the scorer checks the question IDs, wording and option order before joining the model answers.

```bash
python3 scripts/answer_quality.py --suite facts --score --pair checked-prompts.jsonl model-prompts.jsonl model-answers.jsonl < checked-answers.jsonl
```

With `--compare-variants`, pass one `--pair` per variant in wording order. The accuracy difference is final minus model accuracy. The 95% bootstrap interval resamples complete scenarios within each family, keeping variants together.

## Workloads

`system-prefix` measures exactly `--runs` requests, with a minimum of three. It starts with an initial instruction, repeats it for distinct questions, and changes it for the final request. `mixed` retains every planned request in the instruction cohorts, including failures. The cache cohorts distinguish observed hits, misses and unknowns. Queue wait uses the server's admission timestamp when available.

`--workload` selects what each run sends; `chat`, the default, is the measurement above.

| Workload | Each run sends | Reports |
|---|---|---|
| `prefix` | About 16k tokens of shared context, then a different question | `first_ttft_ms` for the warm-up, timed `ttft_ms`, and server-reported `cached_tokens` |
| `system-prefix` | Repeated system instructions and a different user question | First and warm time to first token, reported cache hits |
| `mixed` | Sessions alternating shared instructions, short requests and unique instructions | Replay budgets and latency by category and overall |
| `prefill` | About 32k tokens that share no prefix with other runs | `ttft_ms`, `prefill_toks`, `prompt_tokens` |
| `concurrent` | `--concurrency` streams at once (2–8, default 4) | Available per-stream rates; `aggregate_end_to_end_toks`, every stream's reported tokens over the round's wall time |
| `replay` | One, two or four synthetic multi-turn sessions | Request counts, goodput and latency percentiles |
| `cold` | One request, without warm-up, to an owned JIT endpoint whose model is unloaded | `ttft_ms` including the model load |

```bash
python3 scripts/mlx-agent bench run --repo <repo> --runtime mlx_lm --base-url http://127.0.0.1:8090 --workload prefix --json
python3 scripts/mlx-agent bench run --runtime mlx_lm --base-url http://127.0.0.1:8090 --api-key-file /private/endpoint.key --workload system-prefix --json
python3 scripts/mlx-agent bench run --runtime mlx_lm --base-url http://127.0.0.1:8090 --api-key-file /private/endpoint.key --workload mixed --runs 3 --turns 2 --concurrency 4 --gen-tokens 24 --ttft-budget-ms 500 --latency-budget-ms 3000 --json
python3 scripts/mlx-agent serve unload --port 8090 --json
python3 scripts/mlx-agent bench run --repo <repo> --runtime mlx_lm --base-url http://127.0.0.1:8090 --workload cold --runs 1 --json
```

`--base-url` measures a runtime at another loopback origin than its standard
port. Each long prompt begins with a tag unique to the invocation, so a later
invocation never reuses an earlier one's prompt cache. Token counts are
approximate; `prompt_tokens` and `cached_tokens` are the server's counts when it
reports them (`usage.prompt_tokens_details.cached_tokens`). `cold` needs
`--runs 1` and the endpoint's `--receipts-dir` when it is not the current
directory, and refuses a loaded model with `model_loaded`. For a protected
endpoint, supply its explicit loopback origin and an owned private key file.
Bench sends the key to that origin for inventory and streaming. Only `chat`
emits evidence and accepts `--export`.

Use `system-prefix` to check whether the instruction segment fits the cache.
The `prefix` workload puts its shared text in the user message and serves as a
control. A missing cache count leaves reuse unknown. In `mixed`, the seed
controls the synthetic inputs. A generation seed would disable MLX-LM
batching. Each category uses the full trial duration for goodput. The fraction
within budget includes failed and skipped requests in the denominator.

## Local inference measurements

On an M5 Max with 128 GB, Qwen3-0.6B-4bit and a 128 MiB instruction cache
reused 858 of 879 tokens on MLX-LM 0.31.3. The mixed command above completed
24 requests per policy. Fixed and adaptive concurrency each met both budgets
on 18 requests. Adaptive scheduling reduced the observed p95 time to first
token from 828 to 633 ms. This single comparison leaves scheduling opt-in.

On MLX 0.33.0 and MLX-LM 0.32.2, two five-trial runs of
`mlx_lm.benchmark` with 2,048 prompt tokens and 64 generated tokens averaged
26,336 and 17,066 prompt tokens/s at the default setting, and 27,657 and
28,620 with `MLX_ENABLE_INT8_QMM=1`. The benchmark reports no kernel identity.
The control varied too much to attribute a speedup to INT8.

The same runtime served the [Cascade 3 4-bit build](https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit/tree/4c140920741482913ea9cc9071387fba1395e226)
through a protected endpoint. Streaming, direct and reasoning answers passed
short checks. The worker peaked at 18 GB. Two matched prompts produced valid
tool names and arguments with thinking enabled and zero valid calls with
thinking disabled. Verify tools for the intended workload before using this
model for actions.

## Concurrent throughput

Concurrent throughput is unavailable if any stream lacks completion counts.
The older `aggregate_decode_toks` field remains `null`: round wall time does
not establish aggregate server decode timing.

## Replay conversations

```bash
python3 scripts/mlx-agent bench run --repo <repo> --runtime mlx_lm --workload replay --seed 42 --runs 3 --turns 3 --concurrency 4 --ttft-budget-ms 500 --latency-budget-ms 5000 --json
```

Set both latency targets before comparing configurations. Each run starts a
fresh set of sessions without a warm-up. The seed fixes the synthetic user
inputs. Each follow-up includes up to 2,048 characters from each previous
answer in that session. The report omits conversation text.

`replay.sample_count` counts attempts, including timeouts. A failed request
ends its session and later turns count as skipped. Goodput counts successful
requests meeting both targets per second of total wall time. Percentiles use
successful attempts. The 95th percentile stays null below 20 successes.
`host_ram_gib` describes installed memory. Peak memory remains null without
a runtime measurement. Replay is diagnostic and cannot be exported as chat evidence.

## Coding workload

```bash
python3 scripts/mlx-agent bench coding --repo <repo> --runtime mlx_lm --json
python3 scripts/mlx-agent bench coding --repo <repo> --base-url http://127.0.0.1:8090 --out ./coding-trace.json --json
```

`bench coding` sends at most three streaming chat requests: a `read_file` tool
call for a fixed `clamp.py` fixture, an edit enforcing integer bounds, then an
edit responding to actual test results and adding reversed-bound handling. It
never reads project files. The read tool is available only for the initial
request; edits continue from the actual tool result and assistant responses.
Both edits must pass fixed correctness checks. The checker accepts a restricted
single-function grammar, excludes imports,
attributes, loops, recursion, assignments and arithmetic, and runs it in a
bounded isolated child process. This is a synthetic micro-workload, not a
general Python sandbox or a measure of broad coding ability.

Supported runtimes use local OpenAI-compatible streaming chat and tool calls:
`mlx_lm` (default), `lmstudio`, `mlx-vlm`, and `litellm`. Sampling requests
temperature zero and seed zero. `--gen-tokens` bounds each response to 256–1024
tokens (default 512); `--timeout` bounds all three requests and checks to 1–600
seconds (default 180), excluding the bounded model-inventory lookup.

Results retain each request's client elapsed time, first content/tool delta,
reported token counts, quality checks, and request/response hashes. The exact
conversation is continued between requests, allowing the runtime's existing
prefix cache to operate. `cached_tokens` is reported only from valid server
usage or a complete, consistent MLX-LM `: keepalive processed/total` sequence,
labeled `cache_source`. Progress-derived counts subtract the reported remaining
prompt work from total prompt usage. Missing or inconsistent telemetry stays
`null`. A cache hit or a lower latency alone does not establish a speedup.

`--out` creates a JSON trace with the synthetic transcript using mode 0600 and
refuses an existing file. The transcript is omitted from normal output. Exit
status is 0 for passing quality, 1 for failed quality, and 2 for argument or
runtime errors. Coding results are separate from community benchmark exports.

## Measurement boundaries

- Measures only what is already serving: `model_not_serving` otherwise. Never starts servers (that is `serve`'s job), never downloads. A JIT endpoint loads its model for a bench request as it does for any request; bench never unloads it.
- Loopback-only endpoints, absolute deadlines, bounded responses — the same envelope as verification.
- Decode and prefill tok/s require matching server token counters and stage durations, such as Ollama's usage fields. Reported cached prompt tokens are excluded from uncached prefill throughput. Without these timings, the stage rate is `null` (`n/a` in text output).
- End-to-end tok/s uses the server's reported completion-token count divided by complete client elapsed time, including prompt processing and stream completion. It is reported separately from decode speed.
- TTFT measures time to the first nonempty content event. Queueing, transport and cache behavior can affect it; it does not establish prefill speed. Usage-only responses have no measured TTFT.
- Stream chunks are never counted as tokens. Missing prompt counts remain `null`; no fixed prompt-token estimate is substituted.
- `measurement_method` identifies `server_timings`, `client_wall_clock`, `latency_only`, or `mixed` samples. A metric missing from any timed run has no aggregate value. Decode spread is unavailable without decode timing in every run.
- Per-run samples retain client elapsed time and valid server usage. Peak memory is currently unmeasured and remains `null`.

## Evidence

Results emit `runtime_measured` evidence (`bench-v2`). This can mean latency alone was measured; inspect the method and nullable rates before interpreting speed. `adopt start --measure` runs bench on verified shortlist candidates automatically. Measurement is not a model-quality verdict or a comparative performance result.

## Export and aggregate

`bench run --export <file.jsonl>` appends a bounded schema 2.0 record: repo, chip, runtime, measurement method, requested output-token limit, measured prompt count, and available rates/timings. Export fields omit prompts, logs, and hostnames. The supplied model identifier is retained verbatim and can identify a private repository or local path. A missing chip prevents export.

`bench aggregate` emits schema 2.0 and retains the newest record per (repo, chip, runtime, measurement method, requested output limit, measured prompt count). Each entry's `samples` counts retained export records, not timed inference runs. Different servers, methods, and workload bounds remain separate. Schema 1.0 exports remain readable and appear under `legacy_unclassified`; historical token rates are not reclassified as server timings.

Community lookup omits a repo/chip annotation when multiple groups match, rather than selecting an arbitrary runtime or averaging unlike results. Existing schema 1.0 community files remain readable and their methodology is labeled legacy.

## Compare Strata and Splash

Serve one prepared Strata profile with both runtimes, then bench each server with the same workload. Pass each server's model ID as `/v1/models` lists it; Splash lists `local/<profile name>`.

```bash
python3 scripts/mlx-agent serve start --path /absolute/strata/profile --runtime strata --port 8084 --json
python3 scripts/mlx-agent serve start --path /absolute/strata/profile --runtime splash --port 8086 --json
python3 scripts/mlx-agent bench run --repo <strata model id> --runtime strata --workload chat --export ./bench-exports/flash.jsonl --json
python3 scripts/mlx-agent bench run --repo <splash model id> --runtime splash --workload chat --export ./bench-exports/flash.jsonl --json
python3 scripts/mlx-agent bench aggregate --exports ./bench-exports --out ./aggregate.json
```

Only the chat workload supports `--export`. To compare prefill, replace
`--workload chat` with `--workload prefill`, omit `--export` and its path,
and compare the two JSON measurements directly.

Both start commands need their reviewed `--confirm --preview-hash` step. `--runtime strata` and `--runtime splash` default to ports 8084 and 8086. Run one server at a time when memory cannot hold both models.

The same pattern compares MLX-LM and Splash on one quantized MLX model. Splash reads the existing MLX weights in place:

```bash
python3 scripts/mlx-agent serve start --repo <mlx repo> --runtime mlx_lm --port 8080 --json
python3 scripts/mlx-agent serve start --repo <mlx repo> --runtime splash --port 8086 --json
python3 scripts/mlx-agent bench run --repo <mlx repo> --runtime mlx_lm --workload chat --export ./bench-exports/mlx.jsonl --json
python3 scripts/mlx-agent bench run --repo <mlx repo> --runtime splash --workload chat --export ./bench-exports/mlx.jsonl --json
```

Anonymous exports do not bind weight hashes, runtime revisions, sampler settings, or cache state. For a controlled comparison, record those identities separately and use the same workload and hardware conditions. Repeat prompts may reuse runtime caches; these measurements do not establish cold-start performance.
