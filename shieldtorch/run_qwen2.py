"""Run greedy token-ID generation with a trusted, local native Qwen2 bundle."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .bundle import BundleGate, VerifiedBundle
from .manifest import BundleManifest
from .native_model import NativeCausalLM


def _input_ids(text: str) -> list[int]:
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("input IDs must be a JSON integer array") from exc
    if not isinstance(value, list) or not value or any(
        type(item) is not int or not 0 <= item < 2**63 for item in value
    ):
        raise argparse.ArgumentTypeError("input IDs must be a nonempty JSON array of nonnegative int64 IDs")
    return value


def _nonnegative_int(text: str) -> int:
    try:
        result = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="directory containing the local packed model")
    parser.add_argument("--trusted-manifest", required=True, type=Path,
                        help="operator-trusted BundleManifest JSON, not automatically selected from the bundle")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N (requires a CUDA build for cuda)")
    parser.add_argument("--input-ids", required=True, type=_input_ids, help="flat JSON array of token IDs")
    parser.add_argument("--max-new-tokens", default=8, type=_nonnegative_int)
    args = parser.parse_args(argv)

    def initialize(verified: VerifiedBundle):
        from .qwen2_engine import Qwen2CausalLM

        model = NativeCausalLM.from_pretrained(verified, device=args.device)
        if not isinstance(model, Qwen2CausalLM):
            raise ValueError("bundle must declare the shieldtorch-qwen2-causal-v1 profile")
        return model

    try:
        manifest = BundleManifest.from_bytes(args.trusted_manifest.read_bytes())
        model = BundleGate(args.bundle, manifest).initialize(initialize)
        input_ids = np.asarray([args.input_ids], dtype=np.int64)
        output = model.generate(input_ids, max_new_tokens=args.max_new_tokens, do_sample=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps({"token_ids": output[0].tolist(), "new_token_ids": output[0, input_ids.shape[1]:].tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
