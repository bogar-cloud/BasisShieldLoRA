"""Explicit, synchronous entry-point adapters for model scripts.

The adapters pass structured inputs to trusted application functions. They do
not rewrite model computations, bind validation state to model weights, or
isolate application code. Bundle trust and the trusted system message must be
supplied by the deployment, not by an untrusted request.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
import inspect
from typing import Any, TypeVar

from .bundle import BundleGate, VerifiedBundle
from .neurosymbolic import RoleBoundaryGuard, ValidatedContext

_T = TypeVar("_T")


def _require_synchronous(callback: Callable[..., Any]) -> None:
    if not callable(callback):
        raise TypeError("expected a callable entry point")
    if (
        inspect.iscoroutinefunction(callback)
        or inspect.isasyncgenfunction(callback)
        or inspect.isgeneratorfunction(callback)
    ):
        raise TypeError("shieldtorch entry points must be synchronous and non-generator")


def _call_synchronous(callback: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    value = callback(*args, **kwargs)
    if inspect.iscoroutine(value) and inspect.getcoroutinestate(value) == inspect.CORO_CREATED:
        # A synchronous function can nevertheless return a coroutine. Do not
        # publish it as an initialized model or leave it to be awaited later.
        value.close()
    if inspect.isawaitable(value) or inspect.isasyncgen(value) or inspect.isgenerator(value):
        raise TypeError("shieldtorch entry points must return a completed result")
    return value


def requires_verified_bundle(
    builder: Callable[..., _T],
) -> Callable[..., _T]:
    """Adapt `builder(bundle: VerifiedBundle, ...)` to an explicit gate.

    Invoke the decorated function with a deployment-provisioned
    `bundle_gate=gate` and any normal arguments. These are forwarded to
    the builder after the verified bundle, and only after the gate has
    checked its required files. A failed gate does not run the builder.
    """
    _require_synchronous(builder)

    @wraps(builder)
    def initialize(*args: Any, bundle_gate: BundleGate[_T], **kwargs: Any) -> _T:
        if not isinstance(bundle_gate, BundleGate):
            raise TypeError("bundle_gate must be a BundleGate")

        def bind(bundle: VerifiedBundle) -> _T:
            return _call_synchronous(builder, bundle, *args, **kwargs)

        return bundle_gate.initialize(bind)

    return initialize


def requires_validated_roles(
    handler: Callable[..., _T],
) -> Callable[..., _T]:
    """Adapt `handler(context: ValidatedContext, ...)` to explicit role inputs.

    The application supplies `system_text` from its trusted configuration and
    `user_text` separately. The handler is called only after role validation.
    This is structured, syntactic validation, not a semantic safety guarantee.
    """
    _require_synchronous(handler)

    @wraps(handler)
    def handle(*args: Any, system_text: str, user_text: str, **kwargs: Any) -> _T:
        context: ValidatedContext = RoleBoundaryGuard.validate(system_text, user_text)
        return _call_synchronous(handler, context, *args, **kwargs)

    return handle


__all__ = ["requires_verified_bundle", "requires_validated_roles"]
