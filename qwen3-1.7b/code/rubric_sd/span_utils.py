"""
Span-to-token mapping utilities for Span-Guided Selective Distillation.

Converts character-level spans (from API) to token-level masks/weights
by reconstructing per-token character offsets from the original token IDs.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def _build_offset_mapping_from_token_ids(
    token_ids,
    tokenizer,
    reference_text,
    pad_token_id=None,
):
    """Build char-level offset mapping by decoding each token individually.

    This avoids the decode->re-encode round-trip problem: re-tokenizing decoded
    text may produce different tokens than the original, causing offset misalignment.
    Instead, we decode each original token and greedily align it to the reference text.

    Args:
        token_ids: 1D tensor of token IDs (response only, may include padding).
        tokenizer: HuggingFace tokenizer.
        reference_text: The decoded response text (decoded with skip_special_tokens=True).
        pad_token_id: Padding token ID to skip. If None, inferred from tokenizer.

    Returns:
        List of (start_char, end_char) tuples, one per token.
        Padding and unalignable tokens get (0, 0).
    """
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, 'pad_token_id', None)

    offsets = []
    char_cursor = 0
    ref_len = len(reference_text)

    for token_id in token_ids:
        token_id_int = int(token_id.item()) if hasattr(token_id, 'item') else int(token_id)

        # Skip padding tokens
        if pad_token_id is not None and token_id_int == pad_token_id:
            offsets.append((0, 0))
            continue

        # Decode single token with skip_special_tokens=True to match reference_text
        decoded = tokenizer.decode([token_id_int], skip_special_tokens=True)

        if not decoded:
            # Special token that decodes to empty string
            offsets.append((0, 0))
            continue

        if char_cursor >= ref_len:
            # Past end of reference text
            offsets.append((0, 0))
            continue

        # Try to find this decoded token text starting near cursor
        # Use a generous search window to handle whitespace/normalization gaps
        search_start = max(0, char_cursor - 2)
        search_end = min(ref_len, char_cursor + len(decoded) + 20)
        found_pos = reference_text.find(decoded, search_start, search_end)

        if found_pos >= 0:
            offsets.append((found_pos, found_pos + len(decoded)))
            char_cursor = found_pos + len(decoded)
        else:
            # Try stripped version (handles leading/trailing whitespace differences)
            stripped = decoded.strip()
            if stripped:
                found_pos = reference_text.find(stripped, search_start, search_end)
                if found_pos >= 0:
                    offsets.append((found_pos, found_pos + len(stripped)))
                    char_cursor = found_pos + len(stripped)
                else:
                    # Cannot align -- mark as unalignable but advance cursor
                    # by estimated length to avoid getting stuck
                    offsets.append((0, 0))
                    char_cursor += len(decoded)
            else:
                # Pure whitespace token -- advance cursor
                end_pos = min(char_cursor + len(decoded), ref_len)
                offsets.append((char_cursor, end_pos))
                char_cursor = end_pos

    return offsets


def char_spans_to_token_mask(
    spans,
    response_text,
    tokenizer,
    response_token_ids,
    weight_key="confidence",
    max_coverage=0.25,
):
    """Convert character-level spans to token-level mask and weights.

    Builds per-token char offsets from the original token IDs (avoiding
    decode->re-encode misalignment), then checks overlap with each span.

    Args:
        spans: List of span dicts with start_char, end_char, and weight_key.
        response_text: The decoded response text (response only).
        tokenizer: HuggingFace tokenizer.
        response_token_ids: Token IDs of the response (1D tensor, may include padding).
        weight_key: Key for weight in span dicts ("confidence" or "importance").
        max_coverage: Maximum fraction of response tokens that can be masked.

    Returns:
        Tuple of (span_mask, span_weights), both (response_len,) tensors.
    """
    response_len = len(response_token_ids)
    span_mask = torch.zeros(response_len, dtype=torch.float32)
    span_weights = torch.zeros(response_len, dtype=torch.float32)

    if not spans or not response_text:
        return span_mask, span_weights

    # Build offset mapping from original token IDs (not re-tokenized)
    offset_mapping = _build_offset_mapping_from_token_ids(
        response_token_ids, tokenizer, response_text
    )

    if len(offset_mapping) != response_len:
        logger.warning(
            "Offset mapping length %d != response_len %d, truncating",
            len(offset_mapping), response_len,
        )
        offset_mapping = offset_mapping[:response_len]

    # Count actual (non-padding) tokens for max_coverage calculation
    actual_token_count = sum(1 for s, e in offset_mapping if e > s)
    max_tokens = max(int(actual_token_count * max_coverage), 1)

    # Mark all tokens that overlap with any span
    for span in spans:
        span_start = span["start_char"]
        span_end = span["end_char"]
        weight = float(span.get(weight_key, 0.8))

        for token_idx, (tok_start, tok_end) in enumerate(offset_mapping):
            if tok_end <= tok_start:
                continue
            # Check overlap: token [tok_start, tok_end) intersects span [span_start, span_end)
            if tok_end > span_start and tok_start < span_end:
                span_mask[token_idx] = 1.0
                # If token overlaps multiple spans, keep the highest weight
                span_weights[token_idx] = max(span_weights[token_idx].item(), weight)

    # Enforce max_coverage: keep only highest-weight tokens
    total_marked = int(span_mask.sum().item())
    if total_marked > max_tokens:
        masked_indices = torch.nonzero(span_mask, as_tuple=True)[0]
        weights_at_masked = span_weights[masked_indices]
        _, sorted_idx = weights_at_masked.sort(descending=True)
        tokens_to_remove = sorted_idx[max_tokens:]

        for remove_idx in tokens_to_remove:
            real_idx = masked_indices[remove_idx]
            span_mask[real_idx] = 0.0
            span_weights[real_idx] = 0.0

    return span_mask, span_weights


def build_span_masks_for_batch(
    all_spans,
    response_texts,
    tokenizer,
    response_token_ids_batch,
    prompt_lengths,
    is_wrong,
    max_coverage=0.25,
):
    """Build span masks and weights for an entire batch.

    Args:
        all_spans: List of span lists, one per sample in the batch.
        response_texts: List of decoded response texts.
        tokenizer: HuggingFace tokenizer.
        response_token_ids_batch: (batch_size, response_len) tensor (may be padded).
        prompt_lengths: List of prompt token lengths per sample (unused, kept for API compat).
        is_wrong: List of booleans indicating if each sample is wrong.
        max_coverage: Maximum fraction of response tokens to mask.

    Returns:
        Tuple of:
          - span_masks: (batch_size, response_len) binary tensor
          - span_weights: (batch_size, response_len) float tensor
          - teacher_type_labels: List of short type-label strings for teacher reprompt
    """
    batch_size, response_len = response_token_ids_batch.shape
    span_masks = torch.zeros(batch_size, response_len, dtype=torch.float32)
    span_weights = torch.zeros(batch_size, response_len, dtype=torch.float32)
    teacher_type_labels = []

    for i in range(batch_size):
        spans = all_spans[i] if i < len(all_spans) else []
        response_text = response_texts[i] if i < len(response_texts) else ""
        response_tokens = response_token_ids_batch[i]

        weight_key = "confidence" if is_wrong[i] else "importance"

        mask, weights = char_spans_to_token_mask(
            spans=spans,
            response_text=response_text,
            tokenizer=tokenizer,
            response_token_ids=response_tokens,
            weight_key=weight_key,
            max_coverage=max_coverage,
        )

        span_masks[i] = mask
        span_weights[i] = weights

        # Build short type-label string for teacher reprompt
        type_key = "error_type" if is_wrong[i] else "step_type"
        types = list(dict.fromkeys(s.get(type_key, "unknown") for s in spans))
        teacher_type_labels.append(", ".join(types) if types else "")

    return span_masks, span_weights, teacher_type_labels
