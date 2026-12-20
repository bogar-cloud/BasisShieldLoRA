"""Native C++ PyTorch extension builder for BasisShieldLoRA v2 hot-path.

Compiles Cayley transform Q_t = (I - S_t)(I + S_t)^{-1} and the shielded
forward projection into a native C++ extension, with automatic fallback to
pure PyTorch if a C++ compiler or build toolchain is unavailable.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Condition, get_ident
from types import ModuleType

logger = logging.getLogger(__name__)

_CPP_SOURCE = r"""
#include <torch/extension.h>

// Fast Cayley transform for small rank r: Q = (I - S) * (I + S)^{-1}
torch::Tensor cayley_orthogonal(torch::Tensor S) {
    auto r = S.size(0);
    auto I = torch::eye(r, S.options());
    auto lhs = I - S;
    auto rhs = I + S;
    // Solve rhs^T Q^T = lhs^T  => Q = (solve(rhs.T, lhs.T)).T
    return torch::linalg_solve(rhs.t(), lhs.t(), /*left=*/true).t();
}

// Shielded LoRA projection in permuted space (without applying P2^T)
torch::Tensor shielded_lora_perm_forward(
    torch::Tensor x_lora,
    torch::Tensor perm1,
    torch::Tensor signs1,
    torch::Tensor A_prime,
    torch::Tensor Q_in,
    torch::Tensor Q_out,
    torch::Tensor B_prime,
    double scaling
) {
    auto x_perm = x_lora.index_select(-1, perm1) * signs1;
    auto h0 = torch::matmul(x_perm, A_prime);
    auto h_dyn = torch::matmul(h0, Q_in);
    auto h_unmasked = torch::matmul(h_dyn, Q_out.t());
    return torch::matmul(h_unmasked, B_prime) * scaling;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("cayley_orthogonal", &cayley_orthogonal, "Cayley orthogonal transform O(r)");
    m.def("shielded_lora_perm_forward", &shielded_lora_perm_forward, "Shielded LoRA perm forward");
}
"""

class NativeExtensionError(RuntimeError):
    """The requested native extension could not be loaded."""


def _compile_native_extension(verbose: bool, generation: int) -> ModuleType:
    from torch.utils.cpp_extension import load_inline

    windows = os.name == "nt"
    flags = ["/O2" if windows else "-O3"]
    if generation:
        # A failed load_inline build can be remembered by PyTorch's
        # process-local versioner. Change only an unused compile definition
        # to request a new build without touching its private state.
        define = "/D" if windows else "-D"
        flags.append(f"{define}BASISSHIELD_BUILD_GENERATION={generation}")
    return load_inline(
        name="basis_shield_v2_cpp",
        cpp_sources=[_CPP_SOURCE],
        functions=None,
        extra_cflags=flags,
        # PyTorch selects and manages its user cache, including
        # TORCH_EXTENSIONS_DIR and the on-disk build lock.
        verbose=verbose,
    )


@dataclass(frozen=True, slots=True)
class _BuildOutcome:
    module: ModuleType | None
    error: str | None = None

    def resolve(self, strict: bool) -> ModuleType | None:
        if strict and self.error is not None:
            raise NativeExtensionError(self.error)
        return self.module


@dataclass(slots=True)
class _Flight:
    owner: int
    outcome: _BuildOutcome | None = None


class _NativeExtensionLoader:
    """Process-local single flight; PyTorch manages cross-process builds."""

    def __init__(
        self,
        compile_extension: Callable[[bool, int], ModuleType],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._compile = compile_extension
        self._clock = clock
        self._condition = Condition()
        self._flight: _Flight | None = None
        self._cached: ModuleType | None = None
        self._last_failure: _BuildOutcome | None = None
        self._failures = 0
        self._retry_at = 0.0
        self._next_generation = 0

    def load(
        self, *, force_rebuild: bool = False, strict: bool = False, verbose: bool = False
    ) -> ModuleType | None:
        with self._condition:
            if self._flight is not None:
                flight = self._flight
                if flight.owner == get_ident():
                    raise NativeExtensionError("reentrant native extension load")
                while flight.outcome is None:
                    self._condition.wait()
                return flight.outcome.resolve(strict)
            if not force_rebuild:
                if self._cached is not None:
                    return self._cached
                if self._last_failure is not None and self._clock() < self._retry_at:
                    return self._last_failure.resolve(strict)
            flight = self._flight = _Flight(get_ident())
            generation = self._next_generation
            self._next_generation += 1

        try:
            module = self._compile(verbose, generation)
            if not isinstance(module, ModuleType):
                raise TypeError("PyTorch did not return a Python extension module")
        except BaseException as exc:
            error = f"Native C++ extension load failed ({type(exc).__name__}): {exc}"
            with self._condition:
                # Bound retry frequency under repeated inference calls.
                self._failures = min(self._failures + 1, 5)
                self._retry_at = self._clock() + min(30 * 2 ** (self._failures - 1), 300)
                outcome = self._last_failure = _BuildOutcome(self._cached, error)
                self._complete(flight, outcome)
            fallback = (
                "retaining the last working module"
                if outcome.module is not None
                else "using the PyTorch fallback"
            )
            logger.warning("%s; %s", error, fallback, exc_info=verbose)
            if not isinstance(exc, Exception):
                # Do not swallow cancellation: wake other callers, then let
                # the initiating caller's interrupt propagate.
                raise
        else:
            with self._condition:
                self._cached = module
                self._last_failure = None
                self._failures = 0
                self._retry_at = 0.0
                outcome = _BuildOutcome(module)
                self._complete(flight, outcome)
        return outcome.resolve(strict)

    def _complete(self, flight: _Flight, outcome: _BuildOutcome) -> None:
        # Called under the condition lock. Waiters hold on to the exact flight
        # they joined even if another request starts a new one immediately.
        flight.outcome = outcome
        self._flight = None
        self._condition.notify_all()


_LOADER = _NativeExtensionLoader(_compile_native_extension)


def load_native_extension(
    force_rebuild: bool = False, *, strict: bool = False, verbose: bool = False
) -> ModuleType | None:
    """Load once per process, with bounded retries after optional failures.

    In-flight callers share the current attempt. An optional failure returns the
    last working module or None; a strict failure raises NativeExtensionError.
    force_rebuild requests another build immediately when idle. PyTorch
    still owns on-disk caching. verbose controls the initiating attempt.
    """
    return _LOADER.load(force_rebuild=force_rebuild, strict=strict, verbose=verbose)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build/load the optional native v2 module.")
    parser.add_argument("--strict", action="store_true", help="exit nonzero on any load failure")
    parser.add_argument("--verbose", action="store_true", help="show native build diagnostics")
    args = parser.parse_args(argv)
    try:
        module = load_native_extension(strict=args.strict, verbose=args.verbose)
    except NativeExtensionError as exc:
        parser.exit(status=1, message=f"{exc}\n")
    if module is None:
        print("Native extension unavailable; PyTorch fallback selected. See the build diagnostics.")
    else:
        print("Native C++ extension loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
