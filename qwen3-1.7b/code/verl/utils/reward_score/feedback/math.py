# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hendrycks_math/utils.py

import os
import re
import signal
from typing import Optional
from math_verify import parse as mv_parse, verify as mv_verify

FORMAT_PENALTY = False


def last_boxed_only_string(string: str) -> Optional[str]:
    """Extract the last LaTeX boxed expression from a string.

    Args:
        string: Input string containing LaTeX code

    Returns:
        The last boxed expression or None if not found
    """
    idx = string.rfind(r"\boxed{")
    if idx < 0:
        return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0

    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else ""#None


def all_boxed_strings(string: str) -> list[str]:
    """Extract ALL LaTeX boxed expressions from a string.

    Args:
        string: Input string containing LaTeX code

    Returns:
        List of all boxed expressions found (may be empty)
    """
    results = []
    search_start = 0

    while True:
        idx = string.find(r"\boxed{", search_start)
        if idx < 0:
            break

        i = idx
        right_brace_idx = None
        num_left_braces_open = 0

        while i < len(string):
            if string[i] == "{":
                num_left_braces_open += 1
            if string[i] == "}":
                num_left_braces_open -= 1
                if num_left_braces_open == 0:
                    right_brace_idx = i
                    break
            i += 1

        if right_brace_idx is not None:
            results.append(string[idx : right_brace_idx + 1])
            search_start = right_brace_idx + 1
        else:
            break

    return results


def count_final_answers(string: str) -> int:
    """Count the number of \\boxed{} expressions in the response."""
    return len(all_boxed_strings(string))


def tail_chars_after_last_answer(string: str) -> int:
    """Count characters after the closing brace of the last \\boxed{}.

    Returns 0 if no boxed expression is found.
    """
    idx = string.rfind(r"\boxed{")
    if idx < 0:
        return 0

    # Walk to the matching closing brace
    num_open = 0
    for i in range(idx, len(string)):
        if string[i] == "{":
            num_open += 1
        elif string[i] == "}":
            num_open -= 1
            if num_open == 0:
                tail = string[i + 1 :].strip()
                return len(tail)
    return 0


def has_conflicting_answers(string: str) -> bool:
    """Check if the response contains multiple distinct boxed answers.

    Returns True if there are 2+ boxed expressions with different content.
    """
    all_boxed = all_boxed_strings(string)
    if len(all_boxed) <= 1:
        return False
    contents = {remove_boxed(b) for b in all_boxed}
    return len(contents) > 1


def parse_last_answer_only(string: str) -> Optional[str]:
    """Extract the content of the last \\boxed{} expression.

    Returns None if no boxed expression is found or it is empty.
    """
    last_boxed = last_boxed_only_string(string)
    if last_boxed is None:
        return None
    content = remove_boxed(last_boxed)
    return content if content else None


def remove_boxed(s: str) -> str:
    r"""Remove the LaTeX boxed command from a string.

    Args:
        s: String with format "\boxed{content}"

    Returns:
        The content inside the boxed command
    """
    left = r"\boxed{"
    #assert s[: len(left)] == left, f"box error: {s}"
    #assert s[-1] == "}", f"box error: {s}"
    if s[: len(left)] == left and  s[-1] == "}":
        return s[len(left) : -1]
    else:
        return ""


class timeout:
    def __init__(self, seconds=1, error_message="Timeout"):
        self.seconds = seconds
        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)


def is_correct_strict_box(
    pred: str, gt: str, pause_tokens_index: Optional[list[int]] = None
) -> tuple[int, Optional[str]]:
    """Check if the prediction is correct using strict boxed answer criteria.

    Checks ALL boxed answers in the response — if any one matches the ground
    truth, the prediction is considered correct.  Falls back to the last boxed
    answer in the final 100 characters for the extracted prediction string.

    Args:
        pred: The prediction string
        gt: The ground truth answer
        pause_tokens_index: Indices of pause tokens

    Returns:
        Tuple of (is_correct, extracted_prediction)
    """
    # Extract the last boxed answer from the tail (used as the "primary" prediction)
    if pause_tokens_index is not None:
        assert len(pause_tokens_index) == 4
        tail = pred[pause_tokens_index[-1] - 100 :]
    else:
        tail = pred[-100:]

    last_boxed = last_boxed_only_string(tail)
    primary_pred = remove_boxed(last_boxed) if last_boxed is not None else None

    # Quick check: if the last boxed answer is correct, return immediately
    if primary_pred is not None and primary_pred == gt:
        return True, primary_pred

    # Check ALL boxed answers in the full response
    all_boxed = all_boxed_strings(pred)
    for boxed_expr in all_boxed:
        extracted = remove_boxed(boxed_expr)
        if extracted and extracted == gt:
            return True, extracted

    # None matched by string equality — return primary_pred for math-verify fallback
    return False, primary_pred


def verify(
    solution_str: str, answer: str, pause_tokens_index: Optional[list[int]] = None
) -> bool:
    """Verify if the solution is correct.

    Checks ALL boxed answers — if any one is mathematically equivalent to the
    ground truth, the solution is considered correct.

    Args:
        solution_str: The solution string to verify
        answer: The ground truth answer
        pause_tokens_index: Indices of pause tokens

    Returns:
        Tuple of (is_correct, extracted_prediction)
    """
    correct, pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
    if correct:
        return correct, pred

    if pred is None:
        pred = ""

    # Try math-verify on the primary (last) boxed answer first
    if not correct and pred != "":
        try:
            with timeout(seconds=5):
                gold_expr = mv_parse(answer)
                pred_expr = mv_parse(pred)
                correct = mv_verify(gold_expr, pred_expr)
        except Exception:
            pass

    # If still not correct, try math-verify on ALL boxed answers
    if not correct:
        all_boxed = all_boxed_strings(solution_str)
        for boxed_expr in all_boxed:
            extracted = remove_boxed(boxed_expr)
            if not extracted:
                continue
            try:
                with timeout(seconds=5):
                    gold_expr = mv_parse(answer)
                    pred_expr = mv_parse(extracted)
                    if mv_verify(gold_expr, pred_expr):
                        return True, extracted
            except Exception:
                continue

    return correct, pred


def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info = None,
    pause_tokens_index: Optional[list[int]] = None,
    format_feedback: bool = True,
    correctness_feedback: bool = False,
) -> dict:
    """Compute the reward score for a solution.

    Args:
        solution_str: The solution string
        ground_truth: The ground truth answer
        config: Configuration object containing reward model settings
        pause_tokens_index: Indices of pause tokens

    Returns:
        Reward score (1.0 for correct, 0 for incorrect)
    """
    split = extra_info.get("split", "test")
    was_truncated = extra_info.get("truncated", False)
    # rewV4 toggle: when True, skip the V3 multiplicative soft penalties and
    # use a pure 0/1 score (still keeps the V3 acc/score decoupling so that
    # `is_correct` = pure answer correctness). This restores the strong GRPO
    # signal the original (pre-V2) experiment had — the V2 death spiral came
    # from `acc` being zeroed alongside `score`, NOT from `score` being binary.
    use_rewv4 = bool(int(os.environ.get("REWV4_BINARY_SCORE", "0")))

    # ---- Anti-repetition reward logic (train split only) ----
    # rewV3 design (vs. the broken rewV2):
    #   * `acc`   = pure answer correctness (decoupled from formatting noise).
    #               Used by ray_trainer to set `is_correct` → distill mask.
    #   * `score` = `acc` with multiplicative soft penalties for sloppy formatting.
    #               Used by GRPO as the training reward signal.
    # The old V2 hard-zeroed both `score` AND `acc` on any formatting issue,
    # which mislabeled "answered correctly with markdown decoration" as wrong,
    # piped them into selective-distill, and let the API hand back error spans
    # on actually-correct reasoning → trained the model to NOT write correct
    # reasoning → death spiral (val score collapses from 0.6 → 0.0).
    #
    # For validation/test, keep the original permissive scoring so metrics
    # remain comparable across experiments.
    if split == "train":
        # 1. Truncated → no valid answer; both acc and score = 0.
        if was_truncated:
            return {
                "score": 0.0,
                "acc": 0.0,
                "pred": None,
                "incorrect_format": 0,
                "truncated": 1,
                "truncated_and_missing_answer": 1,
                "feedback": "Your response was truncated because it exceeded the maximum length.",
            }

        # 2. No \boxed{} found → no answer to grade; both 0.
        pred = parse_last_answer_only(solution_str)
        if pred is None:
            return {
                "score": 0.0,
                "acc": 0.0,
                "pred": None,
                "incorrect_format": 1,
                "truncated": 0,
                "truncated_and_missing_answer": 0,
                "feedback": "Your answer had the wrong format. The solution must be given in the format: \\boxed{your_answer}.",
            }

        # 3. Judge answer correctness on the LAST boxed answer (decoupled from
        #    decoration / multiple boxes / tail noise). This is the ground-truth
        #    `acc` signal.
        correct = False
        if pred == ground_truth:
            correct = True
        else:
            try:
                with timeout(seconds=5):
                    gold_expr = mv_parse(ground_truth)
                    pred_expr = mv_parse(pred)
                    correct = mv_verify(gold_expr, pred_expr)
            except Exception:
                pass

        acc = 1.0 if correct else 0.0
        score = acc  # start from pure correctness, then apply soft penalties

        # 4. Soft formatting penalties — multiplicative, never zero out a
        #    correct answer entirely (avoids the V2 death spiral).
        # rewV4: skip soft penalties → score is pure 0/1 (still keep acc
        # decoupled). This restores the strong group-relative GRPO signal the
        # original 0.78 experiment had, while preventing the V2 death spiral
        # via the decoupled `acc` field.
        feedback_parts = []

        if not use_rewv4:
            num_answers = count_final_answers(solution_str)
            if num_answers > 1:
                score *= 0.7
                feedback_parts.append(
                    f"Found {num_answers} boxed answers; please give exactly one final answer."
                )

            tail_len = tail_chars_after_last_answer(solution_str)
            # Threshold relaxed from 8 → 50 chars: a short "Answer: …" line or
            # a markdown "---" separator is fine; only meaningful trailing prose
            # should incur a penalty.
            if tail_len > 50:
                score *= 0.8
                feedback_parts.append(
                    f"Found {tail_len} characters after the final answer; please end "
                    f"with the boxed answer."
                )

            if has_conflicting_answers(solution_str):
                score *= 0.5
                feedback_parts.append(
                    "Your response contains conflicting boxed answers."
                )

        feedback = " ".join(feedback_parts)
        if not correct and correctness_feedback:
            extra = f"Your answer is incorrect. The correct answer is {ground_truth}."
            feedback = (feedback + " " + extra).strip() if feedback else extra

        return {
            "score": score,
            "acc": acc,  # decoupled: pure answer correctness
            "pred": pred,
            "incorrect_format": 0,
            "truncated": 0,
            "truncated_and_missing_answer": 0,
            "feedback": feedback,
        }

    # ---- Validation / test: use original permissive scoring ----
    correct, pred = verify(solution_str, ground_truth, pause_tokens_index)

    reward = 1.0 if correct else 0.0
    score = reward
    incorrect_format = pred is None or pred == ""
    if FORMAT_PENALTY and incorrect_format and (not was_truncated):
        score -= 0.5

    feedback = ""
    if incorrect_format and not was_truncated and format_feedback:
        feedback = "Your answer had the wrong format. The solution must be given in the format: \\boxed{your_answer}."
    elif was_truncated and format_feedback:
        feedback = "Your response was truncated because it exceeded the maximum length."
    elif not correct and correctness_feedback:
        feedback = f"Your answer is incorrect. The correct answer is {ground_truth}."

    return {
        "score": score,
        "acc": reward,
        "pred": pred,
        "incorrect_format": 1 if incorrect_format else 0,
        "truncated": 1 if was_truncated else 0,
        "truncated_and_missing_answer": 1 if incorrect_format and was_truncated else 0,
        "feedback": feedback,
    }
