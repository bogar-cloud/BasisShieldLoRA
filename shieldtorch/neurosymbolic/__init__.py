"""Keep server-provided instructions and user text in separate structured turns.

The application establishes trust before invoking this guard. This module checks
syntax, not intent: it is not a general prompt-injection defense. Preserve the
returned role/text separation when rendering or passing a context downstream.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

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
    "USER_UNTRUSTED",
    "ValidatedContext",
]


class RoleBoundaryError(ValueError):
    """A supplied turn contains an invalid type, role, or reserved delimiter."""


class ContextRole(str, Enum):
    """Trust labels assigned by the application, not parsed from turn text."""

    SYSTEM_TRUSTED = "SYSTEM_TRUSTED"
    USER_UNTRUSTED = "USER_UNTRUSTED"


SYSTEM_TRUSTED = ContextRole.SYSTEM_TRUSTED
USER_UNTRUSTED = ContextRole.USER_UNTRUSTED

ROLE_BOUNDARY_POLICY = "structural-roles-v1"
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


class RoleBoundaryGuard:
    """Validate separately supplied system and user text.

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
