"""
Rubric Generator: generates query-specific diagnostic rubrics via LLM API.

Key design constraint (from arXiv:2603.24472):
  Rubrics must be DIAGNOSTIC (what to verify), NOT solution paths (how to solve).
  They should contain checkpoints, common pitfalls, constraints, and completeness
  requirements — but NEVER intermediate steps, calculations, or final answers.
"""

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit

import requests

logger = logging.getLogger(__name__)

RUBRIC_SYSTEM_PROMPT = """\
You are a mathematics assessment expert. Your task is to generate a query-specific \
diagnostic rubric for a given math problem. The rubric should help a student \
self-check their reasoning process WITHOUT revealing the solution.

IMPORTANT CONSTRAINTS:
- DO NOT include any solution steps, intermediate calculations, or final answers.
- DO NOT say "the answer is..." or "you should compute..." or "apply formula X to get Y".
- DO focus on diagnostic checkpoints: what conditions to verify, what pitfalls to avoid, \
what constraints the answer must satisfy, and what completeness requirements exist.

Output a JSON object with the following structure:
{
  "checkpoints": ["list of key verification points the solver should check"],
  "common_pitfalls": ["list of typical mistakes for this type of problem"],
  "constraints": ["list of constraints the final answer must satisfy"],
  "completeness": ["list of completeness requirements (e.g., all cases considered)"]
}

Be specific to the given problem. Generic advice like "check your work" is not useful."""

# Minimal rubric: tight information bottleneck, not a prose essay.
# Exactly 2 checks + 1 pitfall + 1 constraint, each ≤15 words.
MINIMAL_RUBRIC_SYSTEM_PROMPT = """\
You are a mathematics assessment expert. Generate a MINIMAL diagnostic hint for a math problem.

STRICT FORMAT — output a JSON object with EXACTLY:
- "checks": exactly 2 strings, each ≤15 words. Key conditions to verify.
- "pitfall": exactly 1 string, ≤15 words. The single most likely mistake.
- "constraint": exactly 1 string, ≤15 words. What the answer must satisfy.

Rules:
- NO solution steps, intermediate results, or final answers.
- Be specific to THIS problem, not generic.
- Keep each item as short as possible — telegraphic style.

Example output:
{"checks":["Verify denominator is nonzero for all cases","Check both positive and negative roots"],"pitfall":"Forgetting to test x=0 as boundary","constraint":"Answer must be a positive integer"}"""

# Slot-style rubric: single-line compact format
SLOT_RUBRIC_SYSTEM_PROMPT = """\
You are a mathematics assessment expert. Generate a ONE-LINE diagnostic hint for a math problem.

Output a single line in this exact format:
CHECK1: <≤10 words> | CHECK2: <≤10 words> | PITFALL: <≤10 words> | CONSTRAINT: <≤10 words>

Rules:
- NO solution steps, intermediate results, or final answers.
- Be specific to THIS problem.
- Telegraphic style, as compact as possible.

Example:
CHECK1: verify base case n=1 | CHECK2: confirm induction step closure | PITFALL: sign error in exponent | CONSTRAINT: answer is positive integer"""

RUBRIC_USER_TEMPLATE = """\
Problem:
{problem}

{candidate_context}
Generate a query-specific diagnostic rubric for this problem."""

# Error-aware rubric: sees the student's wrong answer to generate targeted diagnostics.
# Uses minimal style by default (2 checks + 1 pitfall + 1 constraint).
ERROR_AWARE_RUBRIC_SYSTEM_PROMPT = """\
You are a mathematics assessment expert. A student solved a math problem INCORRECTLY. \
Analyze their wrong attempt and generate a MINIMAL diagnostic hint that targets \
the specific error pattern.

STRICT FORMAT — output a JSON object with EXACTLY:
- "checks": exactly 2 strings, each ≤15 words. Key conditions the student likely violated.
- "pitfall": exactly 1 string, ≤15 words. The specific mistake the student made.
- "constraint": exactly 1 string, ≤15 words. What the correct answer must satisfy.

Rules:
- Focus on what went WRONG in this specific attempt.
- NO correct solution steps, intermediate results, or final answers.
- Be specific to THIS error, not generic.
- Keep each item as short as possible — telegraphic style.

Example output:
{"checks":["Verify sign after squaring both sides","Check domain restriction x>0"],\
"pitfall":"Squared equation without checking extraneous roots",\
"constraint":"Answer must be a positive real number"}"""

ERROR_AWARE_RUBRIC_USER_TEMPLATE = """\
Problem:
{problem}

Student's wrong attempt:
{wrong_attempt}

Analyze the error and generate a targeted diagnostic hint."""

GENERIC_RUBRIC_TEXT = """\
Diagnostic Rubric:
- Checkpoints: Verify each step logically follows from the previous. Check boundary conditions. Verify the final answer format.
- Common Pitfalls: Sign errors, off-by-one errors, forgetting edge cases, arithmetic mistakes.
- Constraints: Ensure the answer is in the required format and domain.
- Completeness: Consider all cases. Verify no steps are skipped."""


GENERIC_MINIMAL_RUBRIC_TEXT = (
    "CHECK1: verify each step follows logically | "
    "CHECK2: test boundary conditions | "
    "PITFALL: sign or off-by-one error | "
    "CONSTRAINT: answer in required format"
)

class _QPMRateLimiter:
    """Thread-safe token-bucket rate limiter for API QPM control."""

    def __init__(self, qpm: int):
        self._interval = 60.0 / qpm  # seconds between requests
        self._lock = threading.Lock()
        self._last_request_time = 0.0

    def acquire(self):
        """Block until a request slot is available."""
        with self._lock:
            now = time.monotonic()
            wait_until = self._last_request_time + self._interval
            if now < wait_until:
                time.sleep(wait_until - now)
            self._last_request_time = time.monotonic()


@dataclass
class RubricGeneratorConfig:
    """Configuration for the rubric generator."""

    api_base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = ""  # Read from env RUBRIC_API_KEY; never hardcode
    model: str = "qwen3.5-plus"
    max_tokens: int = 4096  # rubric needs enough space for checkpoints/pitfalls/constraints
    temperature: float = 0.7
    timeout_seconds: int = 120  # increased: qwen3.5-plus has reasoning_content which takes longer
    max_retries: int = 5  # max retry attempts per API call (was -1 = infinite)
    max_concurrent_requests: int = 8
    qpm: int = 90  # queries per minute rate limit
    use_generic_rubric: bool = False
    cache_rubrics: bool = True
    include_candidate_solution: bool = False  # query-specific only; no attempt leakage
    # Rubric style: "verbose" (default 4-section prose), "minimal" (2+1+1 tag-style), "slot" (single-line)
    rubric_style: str = "verbose"
    # Enable thinking mode for rubric generation (qwen3.5-plus deep reasoning)
    enable_thinking: bool = False


class RubricGenerator:
    """Generates query-specific diagnostic rubrics via LLM API calls."""

    def __init__(self, config: Optional[RubricGeneratorConfig] = None):
        self.config = config or RubricGeneratorConfig()
        self._cache: dict[str, str] = {}
        self._rate_limiter = _QPMRateLimiter(self.config.qpm)
        self._session = requests.Session()
        self._session.headers["Content-Type"] = "application/json"
        base = urlsplit(self.config.api_base_url)
        self._local = base.hostname in {"127.0.0.1", "localhost", "::1"}
        if self._local:
            if base.username is not None:
                raise ValueError("Local annotator URL must not contain credentials")
            # The local vLLM server (or SSH tunnel) needs neither proxies nor .netrc.
            self._session.trust_env = False
            self._session.mount(f"{base.scheme}://", requests.adapters.HTTPAdapter(
                pool_maxsize=self.config.max_concurrent_requests,
            ))
        else:
            self._session.headers["Authorization"] = f"Bearer {self.config.api_key}"

    def _get_style_config(self) -> tuple[str, int, float]:
        """Return (system_prompt, max_tokens, temperature) for the current rubric_style."""
        style = self.config.rubric_style
        if style == "minimal":
            return MINIMAL_RUBRIC_SYSTEM_PROMPT, 512, 0.3
        elif style == "slot":
            return SLOT_RUBRIC_SYSTEM_PROMPT, 256, 0.3
        else:
            return RUBRIC_SYSTEM_PROMPT, self.config.max_tokens, self.config.temperature

    def _get_generic_fallback(self) -> str:
        """Return the generic fallback rubric for the current style."""
        if self.config.rubric_style in ("minimal", "slot"):
            return GENERIC_MINIMAL_RUBRIC_TEXT
        return GENERIC_RUBRIC_TEXT

    def generate_rubric(
        self,
        problem: str,
        candidate_solution: Optional[str] = None,
    ) -> str:
        """Generate a query-specific diagnostic rubric for a single problem.

        Args:
            problem: The math problem text.
            candidate_solution: Optional candidate solution for context
                (the rubric generator sees it to understand what to diagnose,
                but the rubric itself must NOT leak the solution).

        Returns:
            Formatted rubric text string.
        """
        if self.config.use_generic_rubric:
            return self._get_generic_fallback()

        cache_key = f"{self.config.rubric_style}:{problem.strip()}"
        if self.config.cache_rubrics and cache_key in self._cache:
            return self._cache[cache_key]

        candidate_context = ""
        if self.config.include_candidate_solution and candidate_solution:
            candidate_context = (
                "A student attempted this problem and produced the following "
                f"(possibly incorrect) solution:\n{candidate_solution}\n\n"
            )

        user_message = RUBRIC_USER_TEMPLATE.format(
            problem=problem,
            candidate_context=candidate_context,
        )

        rubric_text = self._call_api(user_message)

        if self.config.cache_rubrics:
            self._cache[cache_key] = rubric_text

        return rubric_text

    def generate_error_aware_rubric(
        self,
        problem: str,
        wrong_attempt: str,
    ) -> str:
        """Generate a targeted diagnostic rubric based on the student's wrong attempt.

        Unlike generate_rubric which only sees the problem, this method also sees
        the student's incorrect solution to produce error-specific diagnostics.

        Args:
            problem: The math problem text.
            wrong_attempt: The student's incorrect solution text.

        Returns:
            Formatted rubric text string targeting the specific error.
        """
        if self.config.use_generic_rubric:
            return self._get_generic_fallback()

        # No caching for error-aware rubrics: each wrong attempt is unique
        user_message = ERROR_AWARE_RUBRIC_USER_TEMPLATE.format(
            problem=problem,
            wrong_attempt=wrong_attempt,
        )

        rubric_text = self._call_api(
            user_message,
            system_prompt_override=ERROR_AWARE_RUBRIC_SYSTEM_PROMPT,
            max_tokens_override=512,
            temperature_override=0.3,
        )
        return rubric_text

    def generate_error_aware_rubrics_batch(
        self,
        problems: list[str],
        wrong_attempts: list[str],
    ) -> list[str]:
        """Generate error-aware rubrics for a batch of wrong rollouts concurrently.

        Args:
            problems: List of math problem texts.
            wrong_attempts: List of wrong solution texts (one per rollout).

        Returns:
            List of rubric text strings, one per wrong rollout.
        """
        results = [""] * len(problems)

        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_requests) as executor:
            future_to_index = {
                executor.submit(
                    self.generate_error_aware_rubric, problem, attempt
                ): index
                for index, (problem, attempt) in enumerate(
                    zip(problems, wrong_attempts)
                )
            }

            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    logger.warning(
                        "generate_error_aware_rubric failed for index %d: %s",
                        index, exc,
                    )
                    results[index] = ""

        return results

    def generate_rubrics_batch(
        self,
        problems: list[str],
        candidate_solutions: Optional[list[Optional[str]]] = None,
    ) -> list[str]:
        """Generate rubrics for a batch of problems concurrently.

        Args:
            problems: List of math problem texts.
            candidate_solutions: Optional list of candidate solutions.

        Returns:
            List of rubric text strings, one per problem.
        """
        if candidate_solutions is None:
            candidate_solutions = [None] * len(problems)

        results = [""] * len(problems)

        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_requests) as executor:
            future_to_index = {
                executor.submit(
                    self.generate_rubric, problem, solution
                ): index
                for index, (problem, solution) in enumerate(
                    zip(problems, candidate_solutions)
                )
            }

            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    logger.warning(
                        "generate_rubric failed for index %d: %s",
                        index, exc,
                    )
                    results[index] = self._get_generic_fallback()

        return results

    def _call_api(
        self,
        user_message: str,
        system_prompt_override: Optional[str] = None,
        max_tokens_override: Optional[int] = None,
        temperature_override: Optional[float] = None,
        raw_response: bool = False,
    ) -> str:
        """Call the LLM API with retry logic.

        Args:
            user_message: The user message to send.
            system_prompt_override: Override the default system prompt.
            max_tokens_override: Override the default max_tokens.
            temperature_override: Override the default temperature.
            raw_response: If True, return raw content without _format_rubric processing.
                Used by span locate methods that need to parse JSON from the response.

        Returns:
            The rubric text from the API response.
        """
        system_prompt, max_tokens, temperature = self._get_style_config()
        if system_prompt_override is not None:
            system_prompt = system_prompt_override
        if max_tokens_override is not None:
            max_tokens = max_tokens_override
        if temperature_override is not None:
            temperature = temperature_override

        endpoint = f"{self.config.api_base_url}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        max_retries = self.config.max_retries
        if self._local:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            # Bound retries even when a legacy training config requests infinite retries.
            max_retries = 2 if max_retries < 0 else min(max_retries, 2)
        else:
            payload["enable_thinking"] = self.config.enable_thinking
        infinite_retry = (max_retries < 0)
        attempt = 0
        while True:
            self._rate_limiter.acquire()
            try:
                response = self._session.post(
                    endpoint,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                    allow_redirects=not self._local,
                )
                response.raise_for_status()
                data = response.json()

                content = data["choices"][0]["message"]["content"]
                # Strip thinking content if present (e.g., )
                if "</think>" in content:
                    think_end = content.rfind("</think>")
                    content = content[think_end + len("</think>"):].strip()
                if raw_response:
                    return content
                return self._format_rubric(content)

            except Exception as error:
                attempt += 1
                if self._local and attempt > max_retries:
                    raise RuntimeError(
                        f"Local rubric API failed after {attempt} attempts: {error}"
                    ) from error
                wait_time = min(2 ** attempt, 30)  # exponential backoff, cap at 30s
                logger.warning(
                    "API call attempt %d failed: %s. Retrying in %ds...",
                    attempt,
                    error,
                    wait_time,
                )
                time.sleep(wait_time)
                if not infinite_retry and attempt > max_retries:
                    logger.error(
                        "All %d API attempts failed. Last error: %s",
                        attempt,
                        error,
                    )
                    raise RuntimeError(
                        f"Rubric API failed after {attempt} attempts: {error}"
                    ) from error

    def _format_rubric(self, raw_content: str) -> str:
        """Format the raw API response into a clean rubric text.

        Attempts to parse JSON; falls back to using raw text if parsing fails.
        Format depends on self.config.rubric_style.

        Args:
            raw_content: Raw text from the API response.

        Returns:
            Formatted rubric string.
        """
        style = self.config.rubric_style

        # Slot-style: expect a single line, return as-is (strip whitespace)
        if style == "slot":
            cleaned = raw_content.strip()
            # If it looks like valid slot format, return directly
            if "CHECK1:" in cleaned or "PITFALL:" in cleaned:
                return cleaned
            # Try to parse JSON and convert to slot format
            try:
                json_start = cleaned.find("{")
                json_end = cleaned.rfind("}") + 1
                if json_start >= 0 and json_end > json_start:
                    data = json.loads(cleaned[json_start:json_end])
                    return self._json_to_slot_text(data)
            except (json.JSONDecodeError, KeyError):
                pass
            return cleaned

        # Minimal or verbose: try JSON parsing
        try:
            json_start = raw_content.find("{")
            json_end = raw_content.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                rubric_data = json.loads(raw_content[json_start:json_end])
                if style == "minimal":
                    return self._json_to_minimal_text(rubric_data)
                return self._json_to_rubric_text(rubric_data)
        except (json.JSONDecodeError, KeyError):
            pass

        # Fallback: use raw text as-is
        if style == "minimal":
            return raw_content.strip()
        return f"Diagnostic Rubric:\n{raw_content.strip()}"

    def _json_to_rubric_text(self, rubric_data: dict) -> str:
        """Convert parsed JSON rubric to formatted text.

        Args:
            rubric_data: Dictionary with rubric fields.

        Returns:
            Formatted rubric text.
        """
        sections = []

        if "checkpoints" in rubric_data and rubric_data["checkpoints"]:
            items = "\n".join(
                f"  - {item}" for item in rubric_data["checkpoints"]
            )
            sections.append(f"Key Checkpoints:\n{items}")

        if "common_pitfalls" in rubric_data and rubric_data["common_pitfalls"]:
            items = "\n".join(
                f"  - {item}" for item in rubric_data["common_pitfalls"]
            )
            sections.append(f"Common Pitfalls:\n{items}")

        if "constraints" in rubric_data and rubric_data["constraints"]:
            items = "\n".join(
                f"  - {item}" for item in rubric_data["constraints"]
            )
            sections.append(f"Answer Constraints:\n{items}")

        if "completeness" in rubric_data and rubric_data["completeness"]:
            items = "\n".join(
                f"  - {item}" for item in rubric_data["completeness"]
            )
            sections.append(f"Completeness Requirements:\n{items}")

        if not sections:
            return GENERIC_RUBRIC_TEXT

        return "Diagnostic Rubric:\n" + "\n".join(sections)

    def _json_to_minimal_text(self, rubric_data: dict) -> str:
        """Convert parsed JSON rubric to minimal tag-style text.

        Expected JSON keys: "checks" (list[str]), "pitfall" (str), "constraint" (str).
        Falls back to verbose-style keys if minimal keys are missing.

        Args:
            rubric_data: Dictionary with rubric fields.

        Returns:
            Compact single-line rubric string.
        """
        checks = rubric_data.get("checks", [])
        pitfall = rubric_data.get("pitfall", "")
        constraint = rubric_data.get("constraint", "")

        # Fallback: if the LLM returned verbose-style keys instead
        if not checks and "checkpoints" in rubric_data:
            checks = rubric_data["checkpoints"][:2]
        if not pitfall and "common_pitfalls" in rubric_data:
            pitfalls = rubric_data["common_pitfalls"]
            pitfall = pitfalls[0] if pitfalls else ""
        if not constraint and "constraints" in rubric_data:
            constraints = rubric_data["constraints"]
            constraint = constraints[0] if constraints else ""

        parts = []
        for index, check in enumerate(checks[:2], start=1):
            parts.append(f"CHECK{index}: {check}")
        if pitfall:
            parts.append(f"PITFALL: {pitfall}")
        if constraint:
            parts.append(f"CONSTRAINT: {constraint}")

        if not parts:
            return GENERIC_MINIMAL_RUBRIC_TEXT

        return " | ".join(parts)

    def _json_to_slot_text(self, rubric_data: dict) -> str:
        """Convert parsed JSON rubric to slot-style single-line text.

        Handles both minimal-style keys (checks/pitfall/constraint) and
        verbose-style keys (checkpoints/common_pitfalls/constraints).

        Args:
            rubric_data: Dictionary with rubric fields.

        Returns:
            Single-line slot-format string.
        """
        # Same logic as minimal — slot and minimal share the same output format
        return self._json_to_minimal_text(rubric_data)

    def clear_cache(self):
        """Clear the rubric cache."""
        self._cache.clear()

    # =========================================================================
    # Span-Guided Selective Distillation: precise span localization
    # =========================================================================

    @staticmethod
    def _split_into_segments(text):
        """Split solution text into numbered segments for unambiguous span localization.

        Uses re.finditer to find segment boundaries, guaranteeing correct char offsets
        without any find()-based substring matching.

        Args:
            text: The solution text to split.

        Returns:
            Tuple of:
              - segments: list of (start_char, end_char, segment_text) tuples
              - numbered_text: string with [0], [1], ... prefixes for API display
        """
        import re

        if not text or not text.strip():
            return [], ""

        # Find all split points: newlines, ". ", ".\n", "$\n"
        split_points = [0]
        for match in re.finditer(r'\n\n|\n|\. |\.\n|\$\$\n', text):
            split_points.append(match.end())
        split_points.append(len(text))

        # Deduplicate and sort
        split_points = sorted(set(split_points))

        segments = []
        numbered_lines = []

        for i in range(len(split_points) - 1):
            start_char = split_points[i]
            end_char = split_points[i + 1]
            part = text[start_char:end_char]
            stripped = part.strip()

            if not stripped:
                continue

            segment_id = len(segments)
            segments.append((start_char, end_char, part))
            numbered_lines.append(f"[{segment_id}] {stripped}")

        numbered_text = "\n".join(numbered_lines)
        return segments, numbered_text

    def locate_error_spans(self, problem, wrong_solution):
        """Locate error spans in a wrong student solution using segment IDs.

        Splits the solution into numbered segments, asks the API to identify
        error segments by ID, then maps back to char offsets.

        Args:
            problem: The math problem text.
            wrong_solution: The student's incorrect solution text.

        Returns:
            List of dicts with start_char, end_char, error_type, confidence.
        """
        from rubric_sd.rubric_prompts import (
            SPAN_LOCATE_ERROR_SYSTEM,
            SPAN_LOCATE_USER_TEMPLATE,
        )

        segments, numbered_text = self._split_into_segments(wrong_solution)
        if not segments:
            logger.warning("locate_error_spans: no segments from solution (len=%d)", len(wrong_solution))
            return []

        user_message = SPAN_LOCATE_USER_TEMPLATE.format(
            problem=problem,
            numbered_solution=numbered_text,
        )

        raw_response = self._call_api(
            user_message,
            system_prompt_override=SPAN_LOCATE_ERROR_SYSTEM,
            max_tokens_override=1024,
            temperature_override=0.3,
            raw_response=True,
        )

        result = self._parse_span_response(
            raw_response, segments, span_key="error_spans", weight_key="confidence"
        )
        if not result:
            logger.warning(
                "locate_error_spans: parsed 0 spans from API response. "
                "num_segments=%d, raw_response[:300]=%s",
                len(segments), repr(raw_response[:300]),
            )
        return result

    def locate_key_spans(self, problem, correct_solution):
        """Locate key reasoning spans in a correct student solution using segment IDs.

        Splits the solution into numbered segments, asks the API to identify
        key reasoning segments by ID, then maps back to char offsets.

        Args:
            problem: The math problem text.
            correct_solution: The student's correct solution text.

        Returns:
            List of dicts with start_char, end_char, step_type, importance.
        """
        from rubric_sd.rubric_prompts import (
            SPAN_LOCATE_KEY_SYSTEM,
            SPAN_LOCATE_USER_TEMPLATE,
        )

        segments, numbered_text = self._split_into_segments(correct_solution)
        if not segments:
            return []

        user_message = SPAN_LOCATE_USER_TEMPLATE.format(
            problem=problem,
            numbered_solution=numbered_text,
        )

        raw_response = self._call_api(
            user_message,
            system_prompt_override=SPAN_LOCATE_KEY_SYSTEM,
            max_tokens_override=1024,
            raw_response=True,
            temperature_override=0.3,
        )

        return self._parse_span_response(
            raw_response, segments, span_key="key_spans", weight_key="importance"
        )

    def locate_error_spans_batch(
        self,
        problems: list[str],
        wrong_solutions: list[str],
    ) -> list[list[dict]]:
        """Locate error spans for a batch of wrong rollouts concurrently.

        Args:
            problems: List of math problem texts.
            wrong_solutions: List of wrong solution texts.

        Returns:
            List of span lists, one per wrong rollout.
        """
        results: list[list[dict]] = [[] for _ in range(len(problems))]

        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_requests) as executor:
            future_to_index = {
                executor.submit(self.locate_error_spans, prob, sol): idx
                for idx, (prob, sol) in enumerate(zip(problems, wrong_solutions))
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    logger.warning("locate_error_spans failed for index %d: %s", idx, exc)
                    results[idx] = []

        return results

    def locate_key_spans_batch(
        self,
        problems: list[str],
        correct_solutions: list[str],
    ) -> list[list[dict]]:
        """Locate key reasoning spans for a batch of correct rollouts concurrently.

        Args:
            problems: List of math problem texts.
            correct_solutions: List of correct solution texts.

        Returns:
            List of span lists, one per correct rollout.
        """
        results: list[list[dict]] = [[] for _ in range(len(problems))]

        with ThreadPoolExecutor(max_workers=self.config.max_concurrent_requests) as executor:
            future_to_index = {
                executor.submit(self.locate_key_spans, prob, sol): idx
                for idx, (prob, sol) in enumerate(zip(problems, correct_solutions))
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    logger.warning("locate_key_spans failed for index %d: %s", idx, exc)
                    results[idx] = []

        return results

    @classmethod
    def locate_key_spans_with_rollout(cls, problems, solutions, tokenizer, rollout, max_model_len):
        """Use the student itself as a NoThink annotator for correct solutions."""
        from rubric_sd.rubric_prompts import SPAN_LOCATE_KEY_SYSTEM, SPAN_LOCATE_USER_TEMPLATE

        max_tokens = 1024
        results = [[] for _ in problems]
        requests = []
        for i, (problem, solution) in enumerate(zip(problems, solutions, strict=True)):
            segments, numbered = cls._split_into_segments(solution)
            if not segments:
                continue
            user = SPAN_LOCATE_USER_TEMPLATE.format(problem=problem, numbered_solution=numbered)
            ids = tokenizer.apply_chat_template(
                [{"role": "system", "content": SPAN_LOCATE_KEY_SYSTEM}, {"role": "user", "content": user}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
            )
            if len(ids) + max_tokens > max_model_len:
                logger.warning("Skipping overlong annotation input %d (%d tokens)", i, len(ids))
                continue
            requests.append((i, segments, ids))

        outputs = rollout.generate_annotations([item[2] for item in requests], max_tokens=max_tokens)
        for (i, segments, _), tokens in zip(requests, outputs, strict=True):
            text = tokenizer.decode(tokens, skip_special_tokens=True).split("</think>")[-1].strip()
            try:
                spans = cls._parse_span_response(text, segments, "key_spans", "importance")
                results[i] = [
                    span for span in spans
                    if 0 < span["importance"] <= 1 and isinstance(span["step_type"], str)
                    and span["start_char"] < span["end_char"]
                ]
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                logger.warning("Malformed self-annotation for item %d: %s", i, exc)
        return results

    @staticmethod
    def _parse_span_response(
        raw_response,
        segments,
        span_key,
        weight_key,
    ):
        """Parse API response into structured span data with char offsets.

        The API returns spans with segment_ids (referencing numbered segments).
        This method maps segment IDs back to char offsets in the original text.

        Args:
            raw_response: Raw API response text (should contain JSON).
            segments: List of (start_char, end_char, text) tuples from _split_into_segments.
            span_key: JSON key for the span list ("error_spans" or "key_spans").
            weight_key: JSON key for the weight ("confidence" or "importance").

        Returns:
            List of dicts with start_char, end_char, type, and weight fields.
        """
        try:
            json_start = raw_response.find("{")
            json_end = raw_response.rfind("}") + 1
            if json_start < 0 or json_end <= json_start:
                logger.warning("No JSON found in span API response")
                return []

            data = json.loads(raw_response[json_start:json_end])
            raw_spans = data.get(span_key, [])
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Failed to parse span API response: %s", exc)
            return []

        type_key = "error_type" if span_key == "error_spans" else "step_type"
        num_segments = len(segments)
        parsed_spans = []

        for span in raw_spans[:3]:  # enforce max 3 spans
            segment_ids = span.get("segment_ids", [])
            if not segment_ids:
                # Fallback: try legacy "text" field with find()
                text = span.get("text", "")
                if not text:
                    continue
                # Legacy find-based fallback (less reliable)
                full_text = "".join(seg[2] for seg in segments)
                start_char = full_text.find(text)
                if start_char < 0:
                    logger.debug("Legacy fallback: span text not found: %.80s...", text)
                    continue
                end_char = start_char + len(text)
            else:
                # Validate segment IDs
                valid_ids = [sid for sid in segment_ids if 0 <= sid < num_segments]
                if not valid_ids:
                    logger.debug("All segment_ids out of range: %s (max=%d)", segment_ids, num_segments - 1)
                    continue

                # Map segment IDs to char range (union of consecutive segments)
                start_char = segments[valid_ids[0]][0]
                end_char = segments[valid_ids[-1]][1]

            weight = float(span.get(weight_key, 0.8))
            span_type = span.get(type_key, "unknown")

            parsed_spans.append({
                "start_char": start_char,
                "end_char": end_char,
                type_key: span_type,
                weight_key: weight,
            })

        return parsed_spans
