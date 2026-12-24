"""
Rubric prompt templates for different experimental conditions.

This module defines the reprompt templates used in the self-distillation loop.
Each template corresponds to a different experimental condition:
  - rubric_feedback: Our method (rubric-conditioned teacher)
  - solution_conditioned: OPSD-style (solution-conditioned teacher, ablation 4)
  - generic_rubric: Generic rubric baseline (ablation 2)
  - free_form_critique: Free-form self-critique baseline (ablation 3)
"""

# =============================================================================
# Our Method: Rubric-Conditioned Teacher
# =============================================================================
# The teacher sees the problem + diagnostic rubric (no solution steps/answers).
# This is the core of our approach.

RUBRIC_FEEDBACK_TEMPLATE = """\
{prompt}

[Internal verification guide — for your eyes only, do NOT restate or reference \
any of these points in your response.]
{rubric}

Solve the problem directly. Do not mention the guide above, do not output \
checklist language, do not state which checks were satisfied. Show your \
mathematical reasoning concisely and end with a boxed answer."""


# =============================================================================
# Minimal Rubric: Compact tag-style hint (information bottleneck)
# =============================================================================
# The teacher sees the problem + a compact one-line hint with 2 checks,
# 1 pitfall, and 1 constraint. Phrased as a "hint" rather than a "rubric"
# to avoid triggering checklist-following behavior.

MINIMAL_RUBRIC_FEEDBACK_TEMPLATE = """\
{prompt}

[Internal hint — use silently, do NOT restate in your answer.]
{rubric}

Solve the problem concisely. Do not mention the hint, do not use checklist \
language, do not state which checks passed. End with a boxed answer."""

# =============================================================================
# Ablation 4: Solution-Conditioned Teacher (OPSD-style)
# =============================================================================
# The teacher sees the problem + a correct reference solution.
# This is the OPSD baseline — we expect it to compress uncertainty.

SOLUTION_CONDITIONED_TEMPLATE = """\
{prompt}

A verified correct solution to this problem is provided below for reference. \
Study it to understand the approach, then produce your own complete solution.

Reference solution:
{successful_previous_attempt}

Now solve the problem yourself, showing all steps clearly."""


# =============================================================================
# Ablation 2: Generic Rubric (not query-specific)
# =============================================================================
# The teacher sees the problem + a generic rubric that applies to all math.

GENERIC_RUBRIC_TEMPLATE = """\
{prompt}

The following general diagnostic rubric applies to mathematical problem solving. \
Use it to guide your reasoning.

Diagnostic Rubric:
- Checkpoints: Verify each step logically follows from the previous. Check \
boundary conditions. Verify the final answer format.
- Common Pitfalls: Sign errors, off-by-one errors, forgetting edge cases, \
arithmetic mistakes.
- Constraints: Ensure the answer is in the required format and domain.
- Completeness: Consider all cases. Verify no steps are skipped.

Carefully solve the problem, paying attention to the diagnostic points above."""


# =============================================================================
# Ablation 3: Free-form Self-Critique
# =============================================================================
# The teacher sees the problem + a free-form critique of the student's attempt.
# This tests whether structured rubric is better than unstructured feedback.

FREE_FORM_CRITIQUE_TEMPLATE = """\
{prompt}

The following is a critique of a previous attempt at this problem:

{critique}

Carefully solve the problem, addressing the issues raised in the critique above."""


# =============================================================================
# Rubric-as-Reward: Same rubric, but used to compute scalar reward
# =============================================================================
# This is for the Rubric-as-Reward baseline (ablation 1).
# The rubric is used by a judge to score solutions, not as teacher conditioning.

# =============================================================================
# Error-Aware Rubric: Per-rollout rubric conditioned on the student's error
# =============================================================================
# The teacher sees the problem + the student's wrong answer, and generates
# a targeted diagnostic rubric that addresses the specific error pattern.

ERROR_AWARE_RUBRIC_FEEDBACK_TEMPLATE = """\
{prompt}

[Internal hint — use silently, do NOT restate in your answer.]
{rubric}

Solve the problem concisely. Do not mention the hint, do not reference the \
previous attempt, do not use checklist language. End with a boxed answer."""

# =============================================================================
# Selective Distillation: Asymmetric Privileged Information
# =============================================================================
# For correct rollouts: teacher sees key reasoning steps / checkpoints
# For wrong rollouts: teacher sees error diagnosis / what was missed

SELECTIVE_CORRECT_TEMPLATE = """\
{prompt}

[Internal guide — DO NOT restate or reference in your response.]
The following are the KEY REASONING STEPS that a correct solution must include:
{key_steps}

Solve the problem directly. Focus especially on the key steps above. \
Do not mention this guide. End with a boxed answer."""

SELECTIVE_WRONG_TEMPLATE = """\
{prompt}

[Internal diagnosis — DO NOT restate or reference in your response.]
A previous attempt at this problem was INCORRECT. The specific errors were:
{error_diagnosis}

Solve the problem correctly, paying special attention to avoiding the errors \
described above. Do not mention the diagnosis. End with a boxed answer."""

# =============================================================================
# Span-Guided Selective Distillation: Precise span localization via API
# =============================================================================
# API only does LOCALIZATION — outputs span positions + type tags.
# Span mask goes directly into loss; teacher gets only short type labels.

# Fixed taxonomy for error types (with short descriptions for teacher prefix)
ERROR_TYPE_TAXONOMY = [
    "missed_case",
    "illegal_step",
    "wrong_constraint",
    "wrong_equivalence",
    "premature_conclusion",
    "format_error",
    "arithmetic_slip",
    "sign_error",
    "off_by_one",
]

ERROR_TYPE_DESCRIPTIONS = {
    "missed_case": "A case or condition was not considered",
    "illegal_step": "An invalid algebraic or logical transformation was applied",
    "wrong_constraint": "A constraint was misread or misapplied",
    "wrong_equivalence": "Two non-equivalent expressions were treated as equal",
    "premature_conclusion": "The conclusion was reached without sufficient justification",
    "format_error": "The answer format does not match what was asked",
    "arithmetic_slip": "A numerical computation error occurred",
    "sign_error": "A sign (positive/negative) was incorrectly handled",
    "off_by_one": "An off-by-one or boundary error occurred",
}

# Fixed taxonomy for key step types (with short descriptions for teacher prefix)
STEP_TYPE_TAXONOMY = [
    "case_split",
    "boundary_check",
    "invariant",
    "substitution",
    "constraint_use",
    "symmetry",
    "construction_step",
    "final_verification",
    "key_formula",
    "insight",
]

STEP_TYPE_DESCRIPTIONS = {
    "case_split": "Correctly split into separate cases",
    "boundary_check": "Verified boundary or edge conditions",
    "invariant": "Identified and used a key invariant",
    "substitution": "Applied a critical substitution or change of variables",
    "constraint_use": "Properly applied a problem constraint",
    "symmetry": "Exploited symmetry to simplify the problem",
    "construction_step": "Constructed a key object or example",
    "final_verification": "Verified the answer satisfies all conditions",
    "key_formula": "Applied the correct formula or theorem",
    "insight": "Made a non-obvious observation that unlocks the solution",
}

SPAN_LOCATE_ERROR_SYSTEM = """\
You are a mathematics error locator. The student's solution is shown as \
numbered segments [0], [1], [2], ... Identify 1-3 root-cause error segments.

You must output ONLY a JSON object with this schema:
{
  "error_spans": [
    {
      "segment_ids": [<int>, ...],
      "error_type": "<one of: missed_case | illegal_step | wrong_constraint | wrong_equivalence | premature_conclusion | format_error | arithmetic_slip | sign_error | off_by_one>",
      "confidence": <float 0.0-1.0>
    }
  ]
}

Rules:
- Use the segment numbers shown in the solution. Each span is 1-3 consecutive segment_ids.
- Select 1-3 error spans. Focus on ROOT CAUSE errors only, not downstream effects.
- If the error is an omission (missing step), select the segment immediately before the gap.
- Do NOT explain, rewrite, or solve the problem. Output ONLY the JSON."""

SPAN_LOCATE_KEY_SYSTEM = """\
You are a mathematics reasoning analyst. The student's solution is shown as \
numbered segments [0], [1], [2], ... Identify 1-3 key reasoning segments — \
the critical decisions or insights that make this solution work.

You must output ONLY a JSON object with this schema:
{
  "key_spans": [
    {
      "segment_ids": [<int>, ...],
      "step_type": "<one of: case_split | boundary_check | invariant | substitution | constraint_use | symmetry | construction_step | final_verification | key_formula | insight>",
      "importance": <float 0.0-1.0>
    }
  ]
}

Rules:
- Use the segment numbers shown in the solution. Each span is 1-3 consecutive segment_ids.
- Select 1-3 key spans. Focus on the most critical mathematical steps.
- Do NOT explain or solve the problem. Output ONLY the JSON."""

SPAN_LOCATE_USER_TEMPLATE = """\
Problem:
{problem}

Student's solution (numbered segments):
{numbered_solution}"""

# =============================================================================
# Span-Guided Teacher Reprompt: Minimal type-label prefix
# =============================================================================
# Teacher only gets short error/step type labels. The span mask (not the teacher)
# decides which tokens participate in privileged guidance.

SPAN_TEACHER_ERROR_TEMPLATE = """\
{prompt}

[Private diagnostic context. Do not mention this context in the response.]
A sampled solution to this problem contains a local reasoning issue of the following type:
{error_descriptions}

When solving, be especially careful around this type of issue. Do not reveal, \
quote, or locate the diagnostic context. Solve the problem independently and \
end with a boxed answer."""

SPAN_TEACHER_KEY_TEMPLATE = """\
{prompt}

[Private diagnostic context. Do not mention this context in the response.]
A successful solution to this problem relies on reasoning steps of the following type:
{step_descriptions}

When solving, make the corresponding reasoning explicit enough to support the \
answer, but do not use checklist language or refer to this context. End with a \
boxed answer."""


def format_error_descriptions(error_types_str):
    """Convert comma-separated error type labels into descriptive bullet points.

    Args:
        error_types_str: e.g. "missed_case, illegal_step"

    Returns:
        Formatted string like:
        - A case or condition was not considered
        - An invalid algebraic or logical transformation was applied
    """
    types = [t.strip() for t in error_types_str.split(",") if t.strip()]
    lines = []
    for error_type in types:
        desc = ERROR_TYPE_DESCRIPTIONS.get(error_type, error_type)
        lines.append(f"- {desc}")
    return "\n".join(lines) if lines else "- Unknown issue"


def format_step_descriptions(step_types_str):
    """Convert comma-separated step type labels into descriptive bullet points.

    Args:
        step_types_str: e.g. "case_split, invariant"

    Returns:
        Formatted string like:
        - Correctly split into separate cases
        - Identified and used a key invariant
    """
    types = [t.strip() for t in step_types_str.split(",") if t.strip()]
    lines = []
    for step_type in types:
        desc = STEP_TYPE_DESCRIPTIONS.get(step_type, step_type)
        lines.append(f"- {desc}")
    return "\n".join(lines) if lines else "- Key reasoning step"

# =============================================================================
# Legacy Step Annotation (kept for backward compatibility)
# =============================================================================

STEP_ANNOTATION_CORRECT_SYSTEM = SPAN_LOCATE_KEY_SYSTEM
STEP_ANNOTATION_WRONG_SYSTEM = SPAN_LOCATE_ERROR_SYSTEM

STEP_ANNOTATION_USER_TEMPLATE = SPAN_LOCATE_USER_TEMPLATE

RUBRIC_JUDGE_PROMPT = """\
You are a mathematics grading assistant. Given a problem, a student's solution, \
and a diagnostic rubric, evaluate the solution.

Problem:
{problem}

Student's Solution:
{solution}

Diagnostic Rubric:
{rubric}

For each rubric item, determine if the student's solution satisfies it. \
Then provide an overall score from 0.0 to 1.0.

Output a JSON object:
{{
  "item_scores": {{"checkpoint_1": true/false, ...}},
  "overall_score": 0.0-1.0,
  "explanation": "brief explanation"
}}"""
