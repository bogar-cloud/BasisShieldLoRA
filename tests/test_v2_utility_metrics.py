"""Deterministic CPU acceptance tests for the ordinary utility metric."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from experiments.v2_hash_chain.utility_metrics import (
    UTILITY_HELD_OUT_PAIRS,
    UTILITY_TRAIN_PAIRS,
    UtilityMetricError,
    causal_token_nll,
    encode_answer,
    evaluate_utility,
    validate_disjoint_utility_splits,
)


def _logits_for_weights(*rows: list[float]) -> torch.Tensor:
    """Log weights give a known probability without depending on Torch CE."""
    return torch.tensor(rows, dtype=torch.float64).log()


def test_causal_shift_score_mask_and_ignore_unscored_nonfinite_logits() -> None:
    logits = _logits_for_weights([1, 3, 2], [1, 1, 1], [4, 2, 6], [1, 1, 1])
    logits[1] = torch.nan  # Its shifted label is ignored.
    logits[3] = torch.nan  # The final output has no next-token target.
    score = causal_token_nll(logits.unsqueeze(0), torch.tensor([[2, 1, -100, 0]]))

    assert score.token_count == 2
    assert score.total_nll == pytest.approx(math.log(2) + math.log(3), abs=1e-6)
    assert score.mean_nll == pytest.approx(math.log(6) / 2, abs=1e-6)
    assert score.perplexity == pytest.approx(math.sqrt(6), rel=1e-6)


def test_token_weighted_batch_matches_separate_examples_in_either_order() -> None:
    first = _logits_for_weights([1, 3], [3, 1], [1, 1], [1, 1])
    second = _logits_for_weights([1, 3], [1, 1], [1, 1], [1, 1])
    logits = torch.stack((first, second))
    labels = torch.tensor([[-100, 0, 0, 1], [-100, 0, -100, -100]])
    combined = causal_token_nll(logits, labels)
    reversed_batch = causal_token_nll(logits.flip(0), labels.flip(0))
    separate = [causal_token_nll(logits[i : i + 1], labels[i : i + 1]) for i in range(2)]

    expected_nll = math.log(4) + math.log(4 / 3) + math.log(2) + math.log(4)
    expected_mean = expected_nll / 4
    example_mean = sum(score.mean_nll for score in separate) / 2
    assert combined.token_count == reversed_batch.token_count == 4
    assert [score.token_count for score in separate] == [3, 1]
    assert combined.total_nll == pytest.approx(expected_nll, abs=1e-6)
    assert combined.total_nll == pytest.approx(reversed_batch.total_nll, abs=1e-6)
    assert combined.total_nll == pytest.approx(sum(score.total_nll for score in separate), abs=1e-6)
    assert combined.mean_nll == pytest.approx(expected_mean, abs=1e-6)
    assert abs(combined.mean_nll - example_mean) > 0.1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_input_uses_fp32_loss_without_silent_cap(dtype: torch.dtype) -> None:
    logits = torch.tensor([[[0.0, -25.0], [1.0, 1.0]]], dtype=dtype)
    score = causal_token_nll(logits, torch.tensor([[-100, 1]]))

    expected = 25.0 + math.log1p(math.exp(-25.0))
    assert score.token_count == 1
    assert score.total_nll == pytest.approx(expected, abs=1e-5)
    assert score.perplexity == pytest.approx(math.exp(expected), rel=1e-5)


def test_perplexity_overflow_is_explicit_without_losing_finite_mean_nll() -> None:
    logits = torch.tensor([[[0.0, -1000.0], [1.0, 1.0]]])
    score = causal_token_nll(logits, torch.tensor([[-100, 1]]))

    assert score.mean_nll == pytest.approx(1000.0)
    with pytest.raises(UtilityMetricError):
        _ = score.perplexity


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_scored_logits_are_rejected(invalid: float) -> None:
    logits = torch.tensor([[[0.0, invalid], [1.0, 1.0]]])
    with pytest.raises(UtilityMetricError):
        causal_token_nll(logits, torch.tensor([[-100, 0]]))


@pytest.mark.parametrize(
    ("shape", "labels"),
    [
        ((0, 2, 2), torch.empty((0, 2), dtype=torch.long)),
        ((1, 1, 2), torch.tensor([[0]])),
        ((1, 3, 2), torch.tensor([[-100, -100, -100]])),
        ((1, 3, 2), torch.tensor([[0, -100, -100]])),
    ],
)
def test_no_targets_after_causal_shift_is_a_typed_error(
    shape: tuple[int, ...], labels: torch.Tensor
) -> None:
    with pytest.raises(UtilityMetricError):
        causal_token_nll(torch.zeros(shape), labels)


@pytest.mark.parametrize(
    ("logits", "labels"),
    [
        (torch.zeros((2, 2)), torch.tensor([[-100, 1]])),
        (torch.zeros((1, 2, 2)), torch.tensor([[-100, 1, 1]])),
        (torch.zeros((1, 2, 2)), torch.tensor([[-100.0, 1.0]])),
        (torch.zeros((1, 2, 2)), torch.tensor([[-100, 2]])),
        (torch.zeros((1, 2, 2)), torch.tensor([[-100, -1]])),
        (torch.zeros((1, 2, 2), dtype=torch.int64), torch.tensor([[-100, 1]])),
    ],
)
def test_invalid_metric_shape_dtypes_or_targets_raise_typed_error(
    logits: torch.Tensor, labels: torch.Tensor
) -> None:
    with pytest.raises(UtilityMetricError):
        causal_token_nll(logits, labels)


class _ChatFixture:
    def __init__(self, *, return_mapping: bool = False, mismatched_prefix: bool = False) -> None:
        self.return_mapping = return_mapping
        self.mismatched_prefix = mismatched_prefix

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True
        assert messages[0]["role"] == "user"
        if add_generation_prompt:
            assert len(messages) == 1
            tokens = [3, 4, 2]
        else:
            assert len(messages) == 2 and messages[1]["role"] == "assistant"
            answer_tokens = [0, 1] if messages[1]["content"] == "first" else [1]
            prefix = [3, 1, 2] if self.mismatched_prefix else [3, 4, 2]
            tokens = prefix + answer_tokens
        return {"input_ids": tokens} if self.return_mapping else tokens


@pytest.mark.parametrize("return_mapping", [False, True])
def test_chat_encoding_masks_exact_prefix_and_keeps_right_truncated_targets(
    return_mapping: bool,
) -> None:
    tokenizer = _ChatFixture(return_mapping=return_mapping)
    ids, labels = encode_answer(tokenizer, "prompt", "first", device="cpu", max_seq_len=5)
    assert ids.dtype == labels.dtype == torch.long
    assert ids.tolist() == [[3, 4, 2, 0, 1]]
    assert labels.tolist() == [[-100, -100, -100, 0, 1]]

    ids, labels = encode_answer(tokenizer, "prompt", "first", device="cpu", max_seq_len=4)
    assert ids.tolist() == [[3, 4, 2, 0]]
    assert labels.tolist() == [[-100, -100, -100, 0]]


@pytest.mark.parametrize("max_seq_len", [2, 3])
def test_chat_truncation_cannot_leave_zero_answer_targets(max_seq_len: int) -> None:
    with pytest.raises(UtilityMetricError):
        encode_answer(_ChatFixture(), "prompt", "first", device="cpu", max_seq_len=max_seq_len)


def test_chat_prompt_mismatch_is_rejected_not_masked_by_length() -> None:
    with pytest.raises(UtilityMetricError):
        encode_answer(
            _ChatFixture(mismatched_prefix=True), "prompt", "first", device="cpu", max_seq_len=16
        )


class _FixedModel:
    training = False

    def __call__(self, *, input_ids: torch.Tensor):
        assert torch.is_inference_mode_enabled()
        distribution = _logits_for_weights([1, 3, 2, 1, 1]).float()
        return SimpleNamespace(logits=distribution.expand(1, input_ids.shape[1], 5))


def test_evaluator_uses_a_token_weighted_corpus_and_is_order_stable() -> None:
    pairs = [("one", "first"), ("two", "second")]
    model = _FixedModel()
    tokenizer = _ChatFixture()
    a = evaluate_utility(model, tokenizer, pairs, device="cpu", max_seq_len=16)
    b = evaluate_utility(model, tokenizer, pairs[::-1], device="cpu", max_seq_len=16)

    expected = math.log(8) + 2 * math.log(8 / 3)
    assert a.token_count == b.token_count == 3
    assert a.total_nll == pytest.approx(expected, abs=1e-6)
    assert b.total_nll == pytest.approx(expected, abs=1e-6)
    assert model.training is False


def test_empty_utility_dataset_is_rejected_before_forward() -> None:
    with pytest.raises(UtilityMetricError):
        evaluate_utility(_FixedModel(), _ChatFixture(), [], device="cpu", max_seq_len=16)


def test_shipped_train_and_held_out_prompts_are_disjoint() -> None:
    assert len(UTILITY_TRAIN_PAIRS) == 16
    assert len(UTILITY_HELD_OUT_PAIRS) == 8
    train_prompts = {" ".join(prompt.casefold().split()) for prompt, _ in UTILITY_TRAIN_PAIRS}
    eval_prompts = {" ".join(prompt.casefold().split()) for prompt, _ in UTILITY_HELD_OUT_PAIRS}
    assert len(train_prompts) == len(UTILITY_TRAIN_PAIRS)
    assert len(eval_prompts) == len(UTILITY_HELD_OUT_PAIRS)
    assert train_prompts.isdisjoint(eval_prompts)
    validate_disjoint_utility_splits(UTILITY_TRAIN_PAIRS, UTILITY_HELD_OUT_PAIRS)


def test_split_validation_rejects_normalized_prompt_overlap_despite_new_answer() -> None:
    with pytest.raises(UtilityMetricError):
        validate_disjoint_utility_splits([("Normal prompt", "train")], [("  ＮＯＲＭＡＬ  PROMPT ", "eval")])
