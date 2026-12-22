"""Exercise the offline question export and exact answer scorer through their CLI."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CASES = [json.loads(line) for line in (ROOT / "benchmarks/answer-quality.jsonl").read_text().splitlines()]


def invoke(*options, answers=()):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/answer_quality.py"), *options],
        input="".join(json.dumps(answer) + "\n" for answer in answers),
        text=True, capture_output=True, timeout=10,
    )


class AnswerQualityTests(unittest.TestCase):
    def test_deductions_are_not_model_misses_and_pairing_checks_choice_order(self):
        prompts = list(map(json.loads, invoke("--suite", "facts", "--prompts", "--with-formats").stdout.splitlines()))
        cases = list(map(json.loads, (ROOT / "benchmarks/facts-holdout.jsonl").read_text().splitlines()))
        rows = [dict(id=c["id"], answer=c["expected"], model_answer="", verification="deduced") for c in cases]
        rows[1].update(model_answer=rows[1]["answer"], verification="confirmed")
        rows[2].update(model_answer="incorrect", verification="corrected")
        args = ("--suite", "facts", "--score")
        attribution = json.loads(invoke(*args, answers=rows).stdout)["attribution"]
        self.assertEqual(attribution["deduced"], len(rows) - 2)
        self.assertEqual((attribution["model"]["correct"], attribution["model"]["total"]), (1, 2))
        with tempfile.TemporaryDirectory() as folder:
            original, reordered, model = [Path(folder) / name for name in ("a", "b", "answers")]
            original.write_text("".join(json.dumps(row) + "\n" for row in prompts))
            reordered.write_text(original.read_text())
            model.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
            pair = (*args, "--pair", original, reordered, model)
            self.assertEqual(invoke(*pair, answers=rows).returncode, 0)
            prompts[0]["choices"].reverse()
            reordered.write_text("".join(json.dumps(row) + "\n" for row in prompts))
            self.assertEqual(invoke(*pair, answers=rows).returncode, 2)

    def test_attempts_exclude_solver_only_rows_and_pair_by_id(self):
        rows = [dict(id=c["id"], answer=c["expected"], requests=1) for c in CASES]
        control = [dict(r) for r in reversed(rows)]
        control[-1]["answer"] = "incorrect"
        rows[0].update(requests=0, verification="deduced", model_answer="")
        rows[1].update(verification="corrected", model_answer="incorrect")
        rows[2].update(answer="incorrect", model_answer=CASES[2]["expected"])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "control.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in control))
            result = invoke("--score", "--baseline", str(path), answers=rows)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            data = report["coverage"]
            self.assertEqual((data["attempted"], data["solver_labels"]), (len(CASES) - 1, {"deduced": 1}))
            self.assertEqual(data["model_on_attempts"]["correct"], len(CASES) - 2)
            self.assertEqual(data["corrected_ids"], [rows[1]["id"]])
            self.assertEqual(data["regressed_ids"], [rows[2]["id"]])
            self.assertEqual(report["paired"]["requests_saved"], 1)
            self.assertEqual(report["paired"]["gained_ids"], [rows[0]["id"]])
            self.assertEqual(report["paired"]["lost_ids"], [rows[2]["id"]])
            for invalid in (control[:-1], control[:-1] + [control[0]], rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in invalid))
                self.assertEqual(invoke("--score", "--baseline", str(path), answers=rows).returncode, 2)

    def test_unknown_counts_do_not_turn_into_assumed_attempts(self):
        rows = [dict(id=c["id"], answer=c["expected"]) for c in CASES]
        rows[0].update(requests=2, truncated=True)
        report = json.loads(invoke("--score", answers=rows).stdout)
        coverage = report["coverage"]
        self.assertEqual((coverage["unknown"], coverage["attempted"]), (len(rows) - 1, 1))
        self.assertEqual(coverage["abstained_ids"], [rows[0]["id"]])
        for bad in (True, -1, 0.5):
            rows[0]["requests"] = bad
            self.assertEqual(invoke("--score", answers=rows).returncode, 2)

    def test_wording_exports_preserve_seed_and_options_without_answer_hints(self):
        self.check_variant_exports("wording", 32)
        self.assertEqual(invoke("--suite", "totals", "--prompts", "--variant", "2").returncode, 2)

    def test_context_exports_exclude_the_replacement_fact_and_both_answer_keys(self):
        self.check_variant_exports("context", 40)

    def check_variant_exports(self, suite, count):
        path = ROOT / f"benchmarks/{suite}-holdout.jsonl"
        cases = list(map(json.loads, path.read_text().splitlines()))
        self.assertEqual(len(cases), count)
        old = [row for other in path.parent.glob("*.jsonl") if other != path
               for row in map(json.loads, other.read_text().splitlines())]
        self.assertTrue({row["id"] for row in cases}.isdisjoint(row["id"] for row in old))
        slots = {}
        prompts = set()
        args = ("--suite", suite, "--prompts", "--with-formats")
        for variant in (1, 2, 3):
            result = invoke(*args, "--variant", str(variant))
            rotated = invoke(*args, "--variant", str(variant), "--rotate-choices")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(rotated.returncode, 0, rotated.stderr)
            for case, row, moved in zip(cases, map(json.loads, result.stdout.splitlines()),
                                        map(json.loads, rotated.stdout.splitlines()), strict=True):
                prompt = [case["prompt"], *case["alternatives"]][variant - 1]
                prompts.add(prompt)
                labels = case["prompt"].split("? Reply with one of ")[1][:-1].split(", ")
                self.assertEqual(row, dict(id=case["id"], prompt=prompt, choices=labels))
                rotated_labels = labels[1:] + labels[:1]
                question = prompt.split("? Reply with one of ")[0]
                self.assertEqual(moved, dict(id=case["id"], choices=rotated_labels,
                                            prompt=question + "? Reply with one of " + ", ".join(rotated_labels) + "."))
                if variant == 1:
                    slots.setdefault(case["category"], []).append(labels.index(case["expected"]))
        self.assertEqual(len(prompts), 3 * count)
        self.assertTrue(prompts.isdisjoint(p for row in old for p in [row["prompt"], *row.get("alternatives", [])]))
        self.assertEqual(set(slots), {"receipt", "fare", "duration", "count"})
        all_slots = [index for group in slots.values() for index in group]
        self.assertEqual([all_slots.count(i) for i in range(4)], [count // 4] * 4)
        for group in slots.values():
            self.assertEqual(len(group), count // 4)
            frequencies = [group.count(i) for i in range(4)]
            self.assertLessEqual(max(frequencies) - min(frequencies), 1)

    def test_wording_scores_match_ids_and_separate_errors_from_missing_predictions(self):
        cases = list(map(json.loads, (ROOT / "benchmarks/wording-holdout.jsonl").read_text().splitlines()))
        rows = [dict(id=c["id"], answer=c["expected"], model_answer=c["expected"]) for c in cases]
        wrong = [next(x for x in c["prompt"].split("one of ")[-1][:-1].split(", ") if x != c["expected"])
                 for c in cases[:2]]
        rows[0]["model_answer"] = wrong[0]
        rows[2]["model_answer"] = ""
        rows[3]["model_answer"] = "invalid"
        with tempfile.TemporaryDirectory() as folder:
            second, third = (Path(folder) / f"{n}.jsonl" for n in (2, 3))
            args = ("--suite", "wording", "--score", "--compare-variants", second, third)
            second.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
            last = [dict(row) for row in rows]
            last[1]["model_answer"] = wrong[1]
            last[4]["truncated"] = True
            third.write_text("".join(json.dumps(row) + "\n" for row in last))
            self.assertEqual(json.loads(invoke(*args, answers=rows).stdout)["correct"], 95)
            result = invoke(*args, "--model-only", answers=rows)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual((report["correct"], report["total"]), (85, 92))
            self.assertEqual(report["scenarios"], dict(total=32, all_correct=27, consistent_wrong=1,
                                                       changed=1, incomplete=3))
            self.assertEqual(report["scenario_ids"]["changed"], [rows[1]["id"]])
            for invalid in (rows[1:], rows + rows[:1]):
                third.write_text("".join(json.dumps(row) + "\n" for row in invalid))
                self.assertEqual(invoke(*args, answers=rows).returncode, 2)

    def test_choice_rotation_preserves_questions_and_changes_every_option_position(self):
        self.check_rotation("choices", "choice-holdout.jsonl", {"position", "quantity", "handoff", "other"})

    def test_semantic_export_keeps_the_same_keys_and_balances_every_position(self):
        self.check_rotation("semantic", "semantic-holdout.jsonl",
                            {"quantity", "event", "transfer", "exclusion", "other"})

    def test_constraint_export_balances_positions_within_each_group_size(self):
        self.check_rotation("constraints", "constraint-holdout.jsonl",
                            {"measurement", "comparison", "transfer", "eligibility", "other"})

    def test_totals_export_has_balanced_positions_and_no_answer_keys(self):
        self.check_rotation("totals", "totals-holdout.jsonl",
                            {"quantity", "relative", "duration", "cost", "other"})

    def check_rotation(self, suite, filename, categories):
        variable = suite in ("constraints", "totals")
        path = ROOT / "benchmarks" / filename
        cases = list(map(json.loads, path.read_text().splitlines()))
        args = ("--suite", suite, "--prompts", "--with-formats")
        original = invoke(*args)
        rotated = invoke(*args, "--rotate-choices")
        self.assertEqual(original.returncode, 0, original.stderr)
        self.assertEqual(rotated.returncode, 0, rotated.stderr)
        old = [row for other in (ROOT / "benchmarks").glob("*.jsonl") if other != path
               for row in map(json.loads, other.read_text().splitlines())]
        for key in ("prompt", "id"):
            values = {row[key] for row in cases}
            self.assertEqual(len(values), 80 if variable else 64)
            self.assertTrue(values.isdisjoint(row[key] for row in old))
        slots = {}
        for case, before, after in zip(cases, map(json.loads, original.stdout.splitlines()),
                                       map(json.loads, rotated.stdout.splitlines()), strict=True):
            text, tail = case["prompt"].split(" Reply with one of ")
            labels = tail.removesuffix(".").split(", ")
            self.assertEqual(len(set(labels)), len(labels))
            self.assertEqual(before, dict(id=case["id"], prompt=case["prompt"], choices=labels))
            moved = labels[1:] + labels[:1]
            self.assertEqual(after, dict(id=case["id"], prompt=text + " Reply with one of " + ", ".join(moved) + ".",
                                         choices=moved))
            slots.setdefault(case["category"], {}).setdefault(len(labels), []).append(labels.index(case["expected"]))
        self.assertEqual(set(slots), categories)
        for category, group in slots.items():
            repetitions = 4 if suite == "choices" or category == "other" else 3
            counts = {3: 1, 4: 2, 5: 1} if variable else {4: repetitions}
            self.assertEqual(set(group), set(counts))
            for size, count in counts.items():
                self.assertEqual(sorted(group[size]), sorted(list(range(size)) * count))
        self.assertEqual(invoke("--suite", suite, "--score", "--rotate-choices").returncode, 2)

    def test_selection_export_is_fresh_and_has_no_keys_or_calculated_answers(self):
        def cases(name):
            path = ROOT / "benchmarks" / (name + ".jsonl")
            return list(map(json.loads, path.read_text().splitlines()))

        fresh = cases("selection-holdout")
        old = CASES + cases("reasoning-holdout") + cases("verification-holdout")
        result = invoke("--suite", "selection", "--prompts", "--with-formats")
        self.assertEqual(result.returncode, 0, result.stderr)
        items = list(map(json.loads, result.stdout.splitlines()))
        for key in ("prompt", "id"):
            values = {item[key] for item in items}
            self.assertEqual(len(values), 48)
            self.assertTrue(values.isdisjoint(row[key] for row in old))
        answers = []
        for item, row in zip(items, fresh, strict=True):
            self.assertEqual(item.pop("id"), row["id"])
            self.assertEqual(item.pop("prompt"), row["prompt"])
            if row["category"] == "choice":
                self.assertEqual(item, {"choices": ["ash", "birch", "oak", "pine"]})
            else:
                self.assertEqual(item, {"max_digits": 6})
            answers.append({"id": row["id"], "answer": row["expected"],
                            "model_answer": "" if row["category"] == "expression" else row["expected"]})
        args = ("--suite", "selection", "--score")
        self.assertEqual(json.loads(invoke(*args, answers=answers).stdout)["correct"], 48)
        self.assertEqual(json.loads(invoke(*args, "--model-only", answers=answers).stdout)["correct"], 36)

    def test_equal_share_questions_have_no_remainder(self):
        path = ROOT / "benchmarks/verification-holdout.jsonl"
        shares = [r for r in map(json.loads, path.read_text().splitlines()) if "shared equally" in r["prompt"]]
        self.assertTrue(shares)
        for row in shares:
            reserved, total, teams = map(int, re.findall(r"\d+", row["prompt"]))
            self.assertEqual(divmod(total - reserved, teams), (int(row["expected"]), 0), row["id"])

    def test_new_holdout_is_disjoint_and_keeps_model_and_verified_scores_separate(self):
        def cases(name):
            return [json.loads(line) for line in (ROOT / f"benchmarks/{name}.jsonl").read_text().splitlines()]

        new = cases("verification-holdout")
        old = CASES + cases("reasoning-holdout")
        for key in ("id", "prompt"):
            values = {row[key] for row in new}
            self.assertEqual(len(values), 96)
            self.assertTrue(values.isdisjoint(row[key] for row in old))
        result = invoke("--suite", "verification", "--prompts", "--with-formats")
        self.assertEqual(result.returncode, 0, result.stderr)
        for item, row in zip(map(json.loads, result.stdout.splitlines()), new, strict=True):
            expected = {"id": row["id"], "prompt": row["prompt"]}
            if row["category"] == "choice":
                expected["choices"] = ["amber", "blue", "green", "red"]
                self.assertIn(row["expected"], expected["choices"])
            else:
                expected["max_digits"] = 6
            self.assertEqual(item, expected)
        replies = [{"id": r["id"], "answer": r["expected"], "model_answer": r["expected"]}
                   for r in reversed(new)]
        replies[-1]["model_answer"] = "999999"
        replies[0]["truncated"] = True
        args = ("--suite", "verification", "--score")
        verified = json.loads(invoke(*args, answers=replies).stdout)
        raw = json.loads(invoke(*args, "--model-only", answers=replies).stdout)
        self.assertEqual((verified["correct"], raw["correct"]), (95, 94))
        self.assertEqual({k: v["total"] for k, v in raw["categories"].items()},
                         {"expression": 32, "story": 32, "choice": 31})
        del replies[-1]["model_answer"]
        self.assertEqual(invoke(*args, "--model-only", answers=replies).returncode, 2)
        self.assertEqual(invoke("--prompts", "--model-only").returncode, 2)

    def test_reasoning_formats_cover_every_alternative_without_exporting_keys(self):
        cases = [json.loads(line) for line in (ROOT / "benchmarks/reasoning-holdout.jsonl").read_text().splitlines()]
        export = invoke("--suite", "reasoning", "--prompts", "--with-formats")
        self.assertEqual(export.returncode, 0, export.stderr)
        rows = [json.loads(line) for line in export.stdout.splitlines()]
        for case, row in zip(cases, rows, strict=True):
            self.assertEqual(row.pop("id"), case["id"])
            self.assertEqual(row.pop("prompt"), case["prompt"])
            if case["expected"].isdigit():
                self.assertEqual(row, {"max_digits": 6})
                self.assertLessEqual(len(case["expected"]), row["max_digits"])
            else:
                self.assertEqual(set(row), {"choices"})
                choices = row["choices"]
                self.assertEqual(choices, sorted(set(choices)))
                self.assertEqual(len(choices), 3 if case["category"] == "routing" else 4)
                self.assertTrue(all(item in case["prompt"] for item in choices))
                self.assertIn(case["expected"], choices)
        self.assertEqual(invoke("--prompts", "--with-formats").returncode, 2)
        self.assertEqual(invoke("--prompts", "--rotate-choices").returncode, 2)
        self.assertEqual(invoke("--suite", "reasoning", "--score", "--with-formats").returncode, 2)

    def test_reasoning_suite_is_distinct_and_graded_by_id(self):
        cases = [json.loads(line) for line in (ROOT / "benchmarks/reasoning-holdout.jsonl").read_text().splitlines()]
        export = invoke("--suite", "reasoning", "--prompts")
        self.assertEqual(export.returncode, 0, export.stderr)
        prompts = [json.loads(line) for line in export.stdout.splitlines()]
        self.assertEqual(prompts, [{"id": row["id"], "prompt": row["prompt"]} for row in cases])
        for key in ("id", "prompt"):
            values = {row[key] for row in prompts}
            self.assertEqual(len(values), 80)
            self.assertTrue(values.isdisjoint(row[key] for row in CASES))
        answers = [{"id": row["id"], "answer": row["expected"]} for row in reversed(cases)]
        answers[0]["truncated"] = True
        scored = invoke("--suite", "reasoning", "--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual((report["correct"], report["content"]["correct"], report["total"]), (79, 79, 80))
        self.assertEqual(report["missed_ids"], [answers[0]["id"]])
        self.assertEqual(invoke("--score", answers=answers).returncode, 2)

    def test_content_accepts_markdown_labels_and_rejects_ambiguous_endings(self):
        variants = {
            "arithmetic-01": "Work shown above.\n**Final answer:** 76",
            "arithmetic-02": "The answer is:\n\n**120.**",
            "arithmetic-03": r"**Answer:** $\boxed{12}$",
            "arithmetic-04": "Therefore, the answer is 48.",
            "arithmetic-05": "One possible answer is 15:30.",
            "logic-01": "Answer: Mei\nCorrection: Lena",
            "logic-02": "**Answer:** NO or YES",
            "logic-03": "I cannot tell.\n**NO**",
        }
        answers = [{"id": r["id"], "answer": variants.get(r["id"], r["expected"])} for r in CASES]
        scored = invoke("--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual(report["correct"], 24)
        self.assertEqual(report["content_only_ids"], sorted(variants)[:4])
        self.assertEqual(report["content"]["missed_ids"], sorted(variants)[4:])

    def test_content_recovers_final_values_without_searching_for_the_key(self):
        replies = {
            "reading-04": "Eli.",
            "reading-06": "I compared both routes.\nFinal answer: **Lake**.",
            "logic-02": "no",
            "logic-03": "NO or YES",
            "arithmetic-01": "I found 76 apples, so the answer is 68.",
            "arithmetic-02": "1200",
            "formatting-02": "2705",
        }
        answers = [{"id": row["id"], "answer": replies.get(row["id"], row["expected"]),
                    "truncated": row["id"] == "formatting-02"} for row in reversed(CASES)]
        scored = invoke("--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual(report["correct"], 25)
        self.assertEqual(report["content"]["correct"], 28)
        self.assertEqual(report["content"]["categories"]["reading"], {"correct": 8, "total": 8})
        self.assertEqual(report["content"]["missed_ids"],
                         ["arithmetic-01", "arithmetic-02", "formatting-02", "logic-03"])
        self.assertEqual(report["content_only_ids"], ["logic-02", "reading-04", "reading-06"])
        self.assertEqual(report["truncated_ids"], ["formatting-02"])
        self.assertNotIn("I compared", scored.stdout)

    def test_prompt_export_and_answer_scoring_are_separate(self):
        export = invoke("--prompts")
        self.assertEqual(export.returncode, 0, export.stderr)
        prompts = [json.loads(line) for line in export.stdout.splitlines()]
        self.assertEqual(prompts, [{"id": case["id"], "prompt": case["prompt"]} for case in CASES])
        self.assertEqual(len({case["id"] for case in prompts}), 32)
        answers = [{"id": row["id"], "answer": " " + row["expected"] + "\n"} for row in reversed(CASES)]
        answers[0]["answer"] = ""
        answers[-1]["answer"] += "extra words"
        scored = invoke("--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual((report["correct"], report["total"]), (30, 32))
        self.assertEqual(set(report["missed_ids"]), {CASES[0]["id"], CASES[-1]["id"]})
        self.assertEqual(report["categories"][CASES[0]["category"]], {"correct": 7, "total": 8})
        self.assertNotIn("extra words", scored.stdout)

    def test_bad_prediction_sets_do_not_produce_scores(self):
        answers = [{"id": row["id"], "answer": row["expected"]} for row in CASES]
        for invalid in ([], [answers[0]], [{"id": "unseen", "answer": "unknown"}],
                        [{"id": answers[-1]["id"], "answer": 1}], [dict(answers[-1], truncated="no")], [None]):
            with self.subTest(invalid=invalid):
                scored = invoke("--score", answers=answers[:-1] + invalid)
                self.assertEqual(scored.returncode, 2)
                self.assertIn("answer_quality.py: error:", scored.stderr)
                self.assertEqual(scored.stdout, "")
                self.assertNotIn("Traceback", scored.stderr)
