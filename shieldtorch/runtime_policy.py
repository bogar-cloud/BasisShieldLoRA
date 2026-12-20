"""Local dashboard policy and redacted diagnostics for the role guard.

Policy changes affect only how native assembly handles configured reserved
user IDs, and whether the client shows an alarm. Structural text validation,
trusted role framing, and bundle-integrity checks are not policy switches.
"""

from __future__ import annotations

import sys
import threading
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .neurosymbolic import (
    SYSTEM_TRUSTED,
    USER_UNTRUSTED,
    RoleBoundaryError,
    RoleBoundaryGuard,
    TokenRoleTemplate,
    ValidatedContext,
    _KEEP_FORMAT,
    _ROLE_TAG,
)

__all__ = [
    "RoleContextBudgetError",
    "RoleGuardViolation",
    "RoleTokenAssemblyError",
    "RuntimePolicy",
    "RuntimePolicyStore",
    "assemble_role_token_ids",
    "guard_role_text",
    "guard_role_token_ids",
]

_TokenPolicy = Literal["reject", "strip"]
_Source = Literal["user", "system"]
_Category = Literal["ROLE_BOUNDARY_VIOLATION", "CONTROL_TOKEN_SPOOF"]
_Span = tuple[int, int]
_RoleOffsets = list[_Span] | tuple[_Span, ...]
_TokenIds = list[int] | tuple[int, ...]
_LINE_SEPARATORS = str.maketrans({"\u2028": "\n", "\u2029": "\n"})
_NATIVE_BUDGET_ERRORS = frozenset({
    "USER_UNTRUSTED token input exceeds max_tokens before filtering",
    "framed prompt exceeds max_tokens",
})


@dataclass(frozen=True, slots=True)
class RuntimePolicy:
    """Immutable snapshot applied to a whole request, never changed mid-request."""

    role_policy: _TokenPolicy = "reject"
    alarm: bool = False

    def __post_init__(self) -> None:
        if type(self.role_policy) is not str or self.role_policy not in ("reject", "strip"):
            raise ValueError("role_policy must be 'reject' or 'strip'")
        if type(self.alarm) is not bool:
            raise ValueError("alarm must be a boolean")

    def to_dict(self) -> dict[str, str | bool]:
        return {"role_policy": self.role_policy, "alarm": self.alarm}


class RuntimePolicyStore:
    """Publish validated snapshots atomically; rejected patches have no effect."""

    def __init__(self, initial: RuntimePolicy | None = None) -> None:
        if initial is not None and type(initial) is not RuntimePolicy:
            raise TypeError("initial policy must be a RuntimePolicy")
        self._lock = threading.Lock()
        self._policy = initial if initial is not None else RuntimePolicy()

    def snapshot(self) -> RuntimePolicy:
        with self._lock:
            return self._policy

    def update(self, **patch: object) -> RuntimePolicy:
        if set(patch) - {"role_policy", "alarm"}:
            raise ValueError("unknown runtime policy field")
        with self._lock:
            if patch:
                values = self._policy.to_dict()
                values.update(patch)
                self._policy = RuntimePolicy(**values)
            return self._policy


class RoleGuardViolation(RoleBoundaryError):
    """Sanitized rejection (or safe-strip evidence), with no text or token content.

    `trigger` is a half-open range of Unicode code points in the original
    field, or None when that range cannot be established exactly. It is not
    a range of bytes or JavaScript UTF-16 code units.
    """

    __slots__ = ("_category", "_source", "_span")

    def __init__(
        self, category: _Category, *, source: _Source | None = None, span: _Span | None = None
    ) -> None:
        super().__init__(
            "configured role-control token encountered" if category == "CONTROL_TOKEN_SPOOF"
            else "role boundary validation failed"
        )
        self._category = category
        self._source = source
        self._span = span

    @property
    def category(self) -> _Category:
        return self._category

    @property
    def trigger(self) -> dict[str, str | int] | None:
        if self._source is None or self._span is None:
            return None
        return {"start": self._span[0], "end": self._span[1], "source": self._source}


class RoleContextBudgetError(ValueError):
    """This request does not fit the remaining context, not a role violation."""

    def __init__(self) -> None:
        super().__init__("request exceeds available model context")


class RoleTokenAssemblyError(ValueError):
    """Unexpected tokenizer or template assembly error, without payload details."""

    def __init__(self) -> None:
        super().__init__("could not assemble tokenized role fields")


def _disallowed(text: str, i: int, ch: str) -> bool:
    if ch in "\n\t" or (ch == "\r" and i + 1 < len(text) and text[i + 1] == "\n"):
        return False
    category = unicodedata.category(ch)
    return category in {"Cc", "Cs"} or (category == "Cf" and ch not in _KEEP_FORMAT)


def _project_span(parts: list[tuple[int, int, str]], view: str, match: _Span) -> _Span | None:
    if "".join(part for _, _, part in parts) != view:
        return None
    start, end = match
    source_start = source_end = None
    cursor = 0
    for lo, hi, part in parts:
        stop = cursor + len(part)
        if cursor < end and start < stop and part:
            # One code point may expand, in which case that original character
            # is necessarily the minimal offset. Do not select only part of a
            # group of distinct characters whose normalization is intertwined.
            if hi - lo > 1 and (start > cursor or end < stop):
                return None
            if source_start is None:
                source_start = lo
            source_end = hi
        cursor = stop
        if cursor >= end:
            break
    return (source_start, source_end) if source_start is not None and source_end is not None else None


def _original_span(text: str, view: str, match: _Span) -> _Span | None:
    if text.translate(_LINE_SEPARATORS) == view:
        return match

    normalize = unicodedata.normalize

    def segment(lo: int, hi: int) -> tuple[int, int, str]:
        return lo, hi, normalize("NFKC", text[lo:hi]).translate(_LINE_SEPARATORS)

    # Handle simple width changes, ligatures and one-to-many normalization.
    span = _project_span([segment(i, i + 1) for i in range(len(text))], view, match)
    if span is not None:
        return span

    # Group canonical non-starters and the vowel/tail ranges that can join
    # Hangul starters. Independently check the resulting normalized view
    # against whole-string normalization before using any proposed mapping.
    parts = []
    lo = 0
    for i, ch in enumerate(text):
        first = normalize("NFKD", ch)[0]
        if i and not (unicodedata.combining(first) or "\u1161" <= first <= "\u1175"
                      or "\u11a8" <= first <= "\u11c2"):
            parts.append(segment(lo, i))
            lo = i
    if text:
        parts.append(segment(lo, len(text)))
    return _project_span(parts, view, match)


def _text_diagnostic(text: object, source: _Source, message: str) -> RoleGuardViolation:
    if type(text) is not str:
        return RoleGuardViolation("ROLE_BOUNDARY_VIOLATION")
    if message.endswith("text contains a disallowed control character"):
        span = next(((i, i + 1) for i, ch in enumerate(text) if _disallowed(text, i, ch)), None)
        return RoleGuardViolation("ROLE_BOUNDARY_VIOLATION", source=source, span=span)
    if message.endswith("text contains a reserved role delimiter"):
        view = unicodedata.normalize("NFKC", text).translate(_LINE_SEPARATORS)
        match = _ROLE_TAG.search(view)
        if match is not None:
            marker = match.group()
            category = ("CONTROL_TOKEN_SPOOF" if marker.startswith("<|") and marker.endswith("|>")
                        else "ROLE_BOUNDARY_VIOLATION")
            return RoleGuardViolation(category, source=source, span=_original_span(text, view, match.span()))
    return RoleGuardViolation("ROLE_BOUNDARY_VIOLATION")


def guard_role_text(system_text: str, user_text: str) -> ValidatedContext:
    """Use the actual structural guard, adding evidence only to confirmed violations."""
    try:
        return RoleBoundaryGuard.validate(system_text, user_text)
    except RoleBoundaryError as exc:
        # Only the validator's fixed role prefixes and reason codes are used.
        # Neither the original exception nor content enters our result.
        message = str(exc)
    if message.startswith(SYSTEM_TRUSTED.value + " "):
        issue = _text_diagnostic(system_text, "system", message)
    elif message.startswith(USER_UNTRUSTED.value + " "):
        issue = _text_diagnostic(user_text, "user", message)
    else:
        issue = RoleGuardViolation("ROLE_BOUNDARY_VIOLATION")
    raise issue


def _possibly_snapshot(ids: _TokenIds, max_tokens: int) -> _TokenIds:
    if type(ids) is list and len(ids) <= max_tokens:
        return tuple(ids)
    return ids


def _reserved_evidence(
    ids: _TokenIds,
    reserved: frozenset[int],
    offsets: _RoleOffsets | None,
    text_length: int,
    source: _Source,
) -> RoleGuardViolation | None:
    if type(ids) not in (tuple, list):
        return None
    for i, token in enumerate(ids):
        if type(token) is not int or token not in reserved:
            continue
        span = None
        if type(offsets) in (tuple, list) and len(ids) == len(offsets):
            pair = offsets[i]
            if type(pair) in (tuple, list) and len(pair) == 2:
                start, end = pair
                if type(start) is int and type(end) is int and 0 <= start < end <= text_length:
                    span = (start, end)
        return RoleGuardViolation("CONTROL_TOKEN_SPOOF", source=source, span=span)
    return None


def assemble_role_token_ids(
    context: ValidatedContext,
    system_ids: _TokenIds,
    user_ids: _TokenIds,
    *,
    template: TokenRoleTemplate,
    policy: RuntimePolicy,
    max_tokens: int,
    system_offsets: _RoleOffsets | None = None,
    user_offsets: _RoleOffsets | None = None,
) -> tuple[tuple[int, ...], RoleGuardViolation | None]:
    """Independently guard the tokenized parts of a structurally validated context.

    The caller tokenizes each validated text directly, separately, with the
    trusted tokenizer and automatic special tokens disabled. Offsets, if
    provided, must be the tokenizer's original Unicode code-point offsets.
    The second result is diagnostic evidence when a reserved user ID was
    safely stripped; it is never used to decide acceptance.

    Context budget overflows and tokenizer/assembly contract errors are
    operational failures, not security violations. The native guard remains
    authoritative for token screening and its complete framing budget.
    """
    if type(context) is not ValidatedContext:
        raise TypeError("context must be a structurally validated context")
    if type(policy) is not RuntimePolicy:
        raise TypeError("policy must be a RuntimePolicy snapshot")
    if type(max_tokens) is not int or not 0 < max_tokens <= sys.maxsize:
        raise RoleContextBudgetError()
    system_ids = _possibly_snapshot(system_ids, max_tokens)
    user_ids = _possibly_snapshot(user_ids, max_tokens)
    try:
        result = RoleBoundaryGuard.build_token_ids(
            system_ids, user_ids, template=template, policy=policy.role_policy, max_tokens=max_tokens
        )
    except RoleBoundaryError as exc:
        message = str(exc)
    else:
        issue = (
            _reserved_evidence(user_ids, frozenset(template.reserved_ids), user_offsets,
                               len(context.user_text), "user")
            if policy.role_policy == "strip" else None
        )
        return result, issue

    if message in _NATIVE_BUDGET_ERRORS:
        raise RoleContextBudgetError()
    if message == "SYSTEM_TRUSTED payload contains a reserved token ID":
        issue = _reserved_evidence(system_ids, frozenset(template.reserved_ids), system_offsets,
                                   len(context.system_text), "system")
    elif message == "USER_UNTRUSTED payload contains a reserved token ID":
        issue = _reserved_evidence(user_ids, frozenset(template.reserved_ids), user_offsets,
                                   len(context.user_text), "user")
    else:
        raise RoleTokenAssemblyError()
    raise issue if issue is not None else RoleGuardViolation("CONTROL_TOKEN_SPOOF")


def guard_role_token_ids(
    system_text: str,
    user_text: str,
    system_ids: _TokenIds,
    user_ids: _TokenIds,
    *,
    template: TokenRoleTemplate,
    policy: RuntimePolicy,
    max_tokens: int,
    system_offsets: _RoleOffsets | None = None,
    user_offsets: _RoleOffsets | None = None,
) -> tuple[tuple[int, ...], RoleGuardViolation | None]:
    """Run both stages when independently tokenized payload IDs already exist."""
    context = guard_role_text(system_text, user_text)
    return assemble_role_token_ids(
        context, system_ids, user_ids, template=template, policy=policy,
        max_tokens=max_tokens, system_offsets=system_offsets, user_offsets=user_offsets
    )
