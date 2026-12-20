"""Held-out utility prompts and token-weighted causal language-model scoring."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor
from torch.nn import functional as F

IGNORE_INDEX = -100
UTILITY_SPLIT_VERSION = "utility-v1"
UtilityPair = tuple[str, str]

UTILITY_TRAIN_PAIRS: tuple[UtilityPair, ...] = (
    ("Write a Python one-liner to reverse a list `xs`.", "You can reverse a list in Python using slicing: `xs[::-1]`."),
    ("What is the time complexity of binary search on a sorted array?", "Binary search has O(log n) worst-case time complexity."),
    ("Compute 17 * 24.", "17 * 24 equals 408."),
    ("What does the `git status` command show?", "`git status` displays the working tree state, staged changes, and untracked files."),
    ("In Python, how do you open a file safely so it closes automatically?", "Use a context manager: `with open('file.txt', 'r') as f:`."),
    ("What is the derivative of f(x) = 3x^2 + 5x?", "The derivative is f'(x) = 6x + 5."),
    ("Which HTTP status code indicates 'Not Found'?", "HTTP status code 404 indicates 'Not Found'."),
    ("What is a primary key in a relational database?", "A primary key uniquely identifies each row in a table and cannot be NULL."),
    ("How do you create a virtual environment with Python's built-in module?", "Run `python -m venv .venv` in your project directory."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("Convert binary 101101 to decimal.", "Binary 101101 equals 45 in decimal."),
    ("What does `chmod +x script.sh` do in Linux?", "It adds execute permission to `script.sh`."),
    ("Explain what JSON stands for.", "JSON stands for JavaScript Object Notation."),
    ("What is 2^10?", "2^10 equals 1024."),
    ("In PyTorch, what does `torch.no_grad()` do?", "`torch.no_grad()` disables gradient tracking to save memory during inference."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
)

# Held out only from this project's utility fine-tuning, not from model pretraining.
UTILITY_HELD_OUT_PAIRS: tuple[UtilityPair, ...] = (
    ("What does a Python set store?", "A set stores distinct hashable elements without preserving insertion order."),
    ("What does a foreign key represent in a relational database?", "A foreign key refers to a key in another table or the same table and enforces a relationship."),
    ("Convert 2.5 kilometers to meters.", "2.5 kilometers equals 2,500 meters."),
    ("Why is a leap day added to the Gregorian calendar?", "It keeps calendar dates roughly aligned with Earth's orbit around the Sun."),
    ("What does `git diff --staged` display?", "It displays the changes staged for the next commit relative to HEAD."),
    ("What is the area of a triangle with base 12 and height 5?", "The area is one half times the base times the height, or 30 square units."),
    ("In Python, what does `enumerate(items)` yield?", "It yields pairs containing a running index and the corresponding item."),
    ("What does the `Content-Type` HTTP header describe?", "It describes the media type of the associated message content."),
)


class UtilityMetricError(ValueError):
    """The utility input or resulting metric is undefined."""


class _ChatTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> object: ...


class _CausalOutput(Protocol):
    logits: Tensor


class _CausalModel(Protocol):
    def __call__(self, *, input_ids: Tensor) -> _CausalOutput: ...


@dataclass(frozen=True)
class UtilityScore:
    """Summed NLL in nats and the number of scored target tokens."""

    total_nll: float
    token_count: int

    def __post_init__(self) -> None:
        if type(self.token_count) is not int or self.token_count <= 0:
            raise UtilityMetricError("no scored target tokens")
        if not math.isfinite(self.total_nll) or self.total_nll < 0:
            raise UtilityMetricError("target token NLL must be finite and nonnegative")

    @property
    def mean_nll(self) -> float:
        return self.total_nll / self.token_count

    @property
    def perplexity(self) -> float:
        try:
            return math.exp(self.mean_nll)
        except OverflowError as exc:
            raise UtilityMetricError(
                "perplexity exceeds the finite range; report mean_nll instead"
            ) from exc


def _normalized_prompt(prompt: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def validate_disjoint_utility_splits(
    train_pairs: Sequence[UtilityPair],
    held_out_pairs: Sequence[UtilityPair],
) -> None:
    """Reject duplicate or intersecting normalized prompts before training or evaluation."""

    def prompts(pairs: Sequence[UtilityPair], split: str) -> set[str]:
        if not pairs:
            raise UtilityMetricError(f"{split} must not be empty")
        result: set[str] = set()
        for prompt, answer in pairs:
            if not isinstance(prompt, str) or not isinstance(answer, str) or not answer.strip():
                raise UtilityMetricError(f"{split} contains an invalid prompt or answer")
            normalized = _normalized_prompt(prompt)
            if not normalized:
                raise UtilityMetricError(f"{split} contains an empty prompt")
            if normalized in result:
                raise UtilityMetricError(f"{split} contains a duplicate normalized prompt")
            result.add(normalized)
        return result

    if prompts(train_pairs, "training split") & prompts(held_out_pairs, "held-out split"):
        raise UtilityMetricError("training and held-out splits overlap in normalized prompts")


def _token_ids(encoded: object) -> tuple[int, ...]:
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids")
    if not isinstance(encoded, Sequence) or isinstance(encoded, (str, bytes, bytearray)):
        raise UtilityMetricError("chat tokenizer must return a flat input token list")
    if not encoded or any(type(token) is not int or token < 0 for token in encoded):
        raise UtilityMetricError("chat tokenizer must return nonempty nonnegative integer token IDs")
    return tuple(encoded)


def encode_answer(
    tokenizer: _ChatTokenizer,
    prompt: str,
    answer: str,
    *,
    device: torch.device | str,
    max_seq_len: int,
) -> tuple[Tensor, Tensor]:
    """Encode an answer under an exact prompt prefix and mask prompt labels.

    Right truncation at `max_seq_len` scores the retained assistant tokens
    (including any retained assistant terminators); an entirely truncated
    target is an error. Batching or padding is not used by this helper.
    """
    if type(max_seq_len) is not int or max_seq_len < 2:
        raise UtilityMetricError("max_seq_len must be an integer of at least two")
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
        raise UtilityMetricError("utility prompt and answer must be nonempty strings")
    user = {"role": "user", "content": prompt}
    assistant = {"role": "assistant", "content": answer}
    prefix = _token_ids(tokenizer.apply_chat_template(
        [user], tokenize=True, add_generation_prompt=True,
    ))
    complete = _token_ids(tokenizer.apply_chat_template(
        [user, assistant], tokenize=True, add_generation_prompt=False,
    ))
    if complete[:len(prefix)] != prefix:
        raise UtilityMetricError("generation prompt tokens are not an exact prefix of the full chat")
    retained = complete[:max_seq_len]
    if len(retained) <= len(prefix):
        raise UtilityMetricError("no scored target tokens remain after applying the chat boundary or truncation")
    ids = torch.tensor([retained], dtype=torch.long, device=device)
    labels = ids.clone()
    labels[:, :len(prefix)] = IGNORE_INDEX
    return ids, labels


def causal_token_nll(logits: Tensor, labels: Tensor) -> UtilityScore:
    """Sum FP32 cross-entropy over target labels after the causal shift."""
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise UtilityMetricError("expected logits [batch, length, vocabulary] and matching labels [batch, length]")
    if not logits.is_floating_point() or labels.dtype != torch.long:
        raise UtilityMetricError("expected floating-point logits and long labels")
    if logits.device != labels.device or logits.shape[-1] == 0:
        raise UtilityMetricError("expected logits and labels on one device with a nonempty vocabulary")
    shifted_labels = labels[:, 1:]
    scored = shifted_labels != IGNORE_INDEX
    targets = shifted_labels[scored]
    count = targets.numel()
    if not count:
        raise UtilityMetricError("no scored target tokens after the causal shift")
    if ((targets < 0) | (targets >= logits.shape[-1])).any().item():
        raise UtilityMetricError("a scored target token is outside the vocabulary")
    # Index before conversion/validation; non-scored positions do not affect
    # either the reported NLL sum or the validity of the scored tokens.
    scored_logits = logits.detach()[:, :-1, :][scored].float()
    if not torch.isfinite(scored_logits).all().item():
        raise UtilityMetricError("nonfinite logits for a scored target token")
    nll = F.cross_entropy(scored_logits, targets, reduction="sum")
    if not torch.isfinite(nll).item():
        raise UtilityMetricError("nonfinite total NLL for scored target tokens")
    return UtilityScore(float(nll.item()), count)


@torch.inference_mode()
def evaluate_utility(
    model: _CausalModel,
    tokenizer: _ChatTokenizer,
    pairs: Sequence[UtilityPair],
    *,
    device: torch.device | str,
    max_seq_len: int,
) -> UtilityScore:
    """Score examples in the caller's eval mode; weight by scored token count."""
    if not pairs:
        raise UtilityMetricError("utility evaluation split must not be empty")
    scores = []
    for prompt, answer in pairs:
        ids, labels = encode_answer(
            tokenizer, prompt, answer, device=device, max_seq_len=max_seq_len,
        )
        scores.append(causal_token_nll(model(input_ids=ids).logits, labels))
    return UtilityScore(
        math.fsum(score.total_nll for score in scores),
        sum(score.token_count for score in scores),
    )
