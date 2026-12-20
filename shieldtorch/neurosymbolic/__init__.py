"""Keep server-provided instructions and user content in separate turns.

The application establishes trust before invoking this guard. This module checks
syntax, not intent: it is not a general prompt-injection defense. Preserve the
returned role/text separation when rendering or passing a context downstream.
The native ID API takes separately tokenized fields, filters operator-configured
control IDs, and forms the final prompt under an explicit trusted template.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol

try:
    from .._core import role_text_issue as _native_role_issue
except ModuleNotFoundError as exc:
    if exc.name != "shieldtorch._core":
        raise
    _native_role_issue = None

__all__ = [
    "ContextRole",
    "ContextTurn",
    "ROLE_BOUNDARY_POLICY",
    "RoleBoundaryError",
    "RoleBoundaryGuard",
    "SYSTEM_TRUSTED",
    "TokenRoleTemplate",
    "USER_UNTRUSTED",
    "ValidatedContext",
]


class RoleBoundaryError(ValueError):
    """A supplied turn or role template violates the boundary contract."""


class ContextRole(str, Enum):
    """Trust labels assigned by the application, not parsed from turn text."""

    SYSTEM_TRUSTED = "SYSTEM_TRUSTED"
    USER_UNTRUSTED = "USER_UNTRUSTED"


SYSTEM_TRUSTED = ContextRole.SYSTEM_TRUSTED
USER_UNTRUSTED = ContextRole.USER_UNTRUSTED

ROLE_BOUNDARY_POLICY = "structural-roles-v1"
_TokenIds = tuple[int, ...] | list[int]
_TokenPolicy = Literal["reject", "strip"]
_ROLE = r"system(?:_trusted)?|user(?:_untrusted)?|assistant|developer|tool"
_ROLE_TAG = re.compile(
    r"</?[ \t]*(?:" + _ROLE + r")[ \t]*>"
    r"|\[/?[ \t]*(?:" + _ROLE + r"|inst)[ \t]*\]"
    r"|<<[ \t]*(?:/[ \t]*)?sys[ \t]*>>"
    r"|<\|[^<>\n]*?\|>"
    r"|^[ \t]*(?:" + _ROLE + r")[ \t]*:",
    flags=re.IGNORECASE | re.MULTILINE,
)
_KEEP_FORMAT = frozenset(("\u200c", "\u200d"))


def _validate_text_python(text: str, role: ContextRole) -> None:
    if type(text) is not str:
        raise RoleBoundaryError(f"{role.value} text must be a str")

    for pos, char in enumerate(text):
        if char in "\n\t" or (
            char == "\r" and pos + 1 < len(text) and text[pos + 1] == "\n"
        ):
            continue
        category = unicodedata.category(char)
        if category in {"Cc", "Cs"} or (category == "Cf" and char not in _KEEP_FORMAT):
            raise RoleBoundaryError(f"{role.value} text contains a disallowed control character")

    # Normalize only the validation view; the original text is never rewritten.
    markers = unicodedata.normalize("NFKC", text)
    markers = markers.replace("\u2028", "\n").replace("\u2029", "\n")
    if _ROLE_TAG.search(markers):
        raise RoleBoundaryError(f"{role.value} text contains a reserved role delimiter")


def _validate_text(text: str, role: ContextRole) -> None:
    if _native_role_issue is None:
        _validate_text_python(text, role)
        return
    if (issue := _native_role_issue(text)) is not None:
        raise RoleBoundaryError(f"{role.value} {issue}")


@dataclass(frozen=True, slots=True)
class ContextTurn:
    """One validated, immutable text field tagged with its application role."""

    role: ContextRole
    text: str

    def __post_init__(self) -> None:
        if type(self.role) is not ContextRole:
            raise RoleBoundaryError("turn role must be a ContextRole value")
        _validate_text(self.text, self.role)


@dataclass(frozen=True, slots=True)
class ValidatedContext:
    """Exactly two separated turns, in system then user order."""

    turns: tuple[ContextTurn, ContextTurn]

    def __post_init__(self) -> None:
        if (
            type(self.turns) is not tuple
            or len(self.turns) != 2
            or any(type(turn) is not ContextTurn for turn in self.turns)
            or self.turns[0].role is not SYSTEM_TRUSTED
            or self.turns[1].role is not USER_UNTRUSTED
        ):
            raise RoleBoundaryError("context must contain a trusted system turn followed by a user turn")

    @property
    def system_text(self) -> str:
        return self.turns[0].text

    @property
    def user_text(self) -> str:
        return self.turns[1].text


class _NativeRoleTemplate(Protocol):
    def build(
        self, system_ids: _TokenIds, user_ids: _TokenIds, *,
        policy: _TokenPolicy, max_tokens: int,
    ) -> tuple[int, ...]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenRoleTemplate:
    """Operator-trusted template for one tokenizer/model.

    Frame sections are exact ID sequences, not text or patterns. The operator
    inventories every structural ID from the trusted tokenizer/model, including
    structural IDs not used in this particular template. Each frame section
    contains at least one such ID; ordinary framing IDs (such as a linefeed or
    role-name token) are allowed. There is intentionally no generic default
    mapping: a number can have a different meaning in a different vocabulary.

    Do not populate this template with values supplied by the end user. Neither
    the template nor its compiled handle holds user content or mutable state.
    """

    vocab_size: int
    system_prefix: _TokenIds
    system_to_user: _TokenIds
    user_to_assistant: _TokenIds
    reserved_ids: _TokenIds
    _native: _NativeRoleTemplate = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Snapshot JSON-loaded lists into immutable sequences. No conversion of
        # entries is allowed: the native constructor checks exact integer types.
        sections = ("system_prefix", "system_to_user", "user_to_assistant", "reserved_ids")
        for name in sections:
            ids = getattr(self, name)
            if type(ids) not in (tuple, list):
                raise RoleBoundaryError(f"{name} must be a built-in list or tuple")
            object.__setattr__(self, name, tuple(ids))
        try:
            from .._core import _RoleTokenTemplate
        except ImportError as exc:
            raise RuntimeError("native RoleBoundaryGuard token-ID support is required") from exc
        try:
            native = _RoleTokenTemplate(
                vocab_size=self.vocab_size, **{name: getattr(self, name) for name in sections},
            )
        except (TypeError, ValueError) as exc:
            raise RoleBoundaryError(str(exc)) from exc
        object.__setattr__(self, "_native", native)


class RoleBoundaryGuard:
    """Validate separately supplied system and user text or token IDs.

    Empty strings, Unicode prose, TAB, LF and CRLF are accepted. Reserved markers
    include role tags, tokenizer-style `<|…|>` delimiters, and line-leading role
    labels with a colon. Apart from line breaks and TAB, control characters are
    rejected; ZWNJ and ZWJ remain valid for normal text and emoji.
    """

    @staticmethod
    def validate(system_text: str, user_text: str) -> ValidatedContext:
        """Return typed turns without treating either text field as markup."""
        return ValidatedContext(
            turns=(
                ContextTurn(SYSTEM_TRUSTED, system_text),
                ContextTurn(USER_UNTRUSTED, user_text),
            )
        )

    @staticmethod
    def build_token_ids(
        system_ids: _TokenIds,
        user_ids: _TokenIds,
        *,
        template: TokenRoleTemplate,
        policy: _TokenPolicy,
        max_tokens: int,
    ) -> tuple[int, ...]:
        """Return one final model prompt in the tokenizer's original ID space.

        Send two payload-only sequences, encoded separately without framing or
        automatic special tokens. The trusted system field cannot contain
        reserved IDs either: a configured reserved ID in that field is an
        operator error. The explicit user policy either rejects the whole
        request or drops only configured reserved IDs, preserving the order of
        all other IDs. Unknown or invalid IDs are never silently dropped.

        Set `max_tokens` to the input budget after reserving generation space;
        it caps both the raw user length and the composed prompt length. Pass
        the result directly to the model. Decoding it and tokenizing it again
        would discard the structural ID guarantee. The guard does not evaluate
        natural-language instructions or verify which tokenizer produced the IDs.
        """
        if type(template) is not TokenRoleTemplate:
            raise RoleBoundaryError("template must be a trusted TokenRoleTemplate")
        try:
            return template._native.build(system_ids, user_ids, policy=policy, max_tokens=max_tokens)
        except (TypeError, ValueError) as exc:
            raise RoleBoundaryError(str(exc)) from exc
