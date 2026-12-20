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


def _parse_ids(text: str, *, allow_empty: bool) -> list[int]:
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("input IDs must be a JSON integer array") from exc
    if not isinstance(value, list) or (not value and not allow_empty) or any(
        type(item) is not int or not 0 <= item < 2**63 for item in value
    ):
        raise argparse.ArgumentTypeError("expected a JSON array of nonnegative int64 IDs" if allow_empty
                                         else "input IDs must be a nonempty JSON array of nonnegative int64 IDs")
    return value


def _input_ids(text: str) -> list[int]:
    return _parse_ids(text, allow_empty=False)


def _payload_ids(text: str) -> list[int]:
    return _parse_ids(text, allow_empty=True)


def _nonnegative_int(text: str) -> int:
    try:
        result = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a nonnegative integer") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return result


def _seed(text: str) -> int:
    result = _nonnegative_int(text)
    if result >= 2**64:
        raise argparse.ArgumentTypeError("prefill seed must fit in uint64")
    return result


def _load_role_template(path: Path):
    from .neurosymbolic import TokenRoleTemplate

    def unique_fields(items):
        fields = {}
        for name, value in items:
            if name in fields:
                raise ValueError(f"duplicate token role template field: {name}")
            fields[name] = value
        return fields

    with path.open("rb") as stream:
        data = stream.read(64 * 1024 + 1)
    if len(data) > 64 * 1024:
        raise ValueError("token role template exceeds 65536 bytes")
    document = json.loads(data, object_pairs_hook=unique_fields)
    if type(document) is not dict:
        raise ValueError("token role template must be a JSON object")
    return TokenRoleTemplate(**document)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="directory containing the local packed model")
    parser.add_argument("--trusted-manifest", required=True, type=Path,
                        help="operator-trusted BundleManifest JSON, not automatically selected from the bundle")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:N (requires a CUDA build for cuda)")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--input-ids", type=_input_ids,
                        help="operator-trusted, already framed JSON token IDs (bypasses role assembly)")
    prompt.add_argument("--user-ids", type=_payload_ids,
                        help="separately tokenized untrusted user payload as JSON IDs")
    parser.add_argument("--system-ids", type=_payload_ids, help="operator-trusted system payload as JSON IDs")
    parser.add_argument("--trusted-role-template", type=Path,
                        help="operator-trusted model token-role template JSON")
    parser.add_argument("--role-policy", choices=("reject", "strip"),
                        help="explicit handling of reserved IDs in untrusted payload")
    parser.add_argument("--key-file", type=Path, help="private raw key file for an optional keyed bundle")
    parser.add_argument("--prefill-seed", type=_seed, help="opt in to a deterministic prefill layout")
    parser.add_argument("--max-new-tokens", default=8, type=_nonnegative_int)
    args = parser.parse_args(argv)
    role_options = (args.system_ids, args.trusted_role_template, args.role_policy)
    if args.user_ids is not None and any(option is None for option in role_options):
        parser.error("--user-ids requires --system-ids, --trusted-role-template and --role-policy")
    if args.input_ids is not None and any(option is not None for option in role_options):
        parser.error("role options require --user-ids, not --input-ids")

    def initialize(verified: VerifiedBundle):
        from .qwen2_engine import Qwen2CausalLM

        key = None
        if args.key_file is not None:
            from .pack_weights import _read_private_key
            key = _read_private_key(args.key_file)
        model = NativeCausalLM.from_pretrained(verified, key=key, device=args.device)
        if not isinstance(model, Qwen2CausalLM):
            raise ValueError("bundle must declare the shieldtorch-qwen2-causal-v1 profile")
        return model

    try:
        manifest = BundleManifest.from_bytes(args.trusted_manifest.read_bytes())
        model = BundleGate(args.bundle, manifest).initialize(initialize)
        ids = args.input_ids
        if args.user_ids is not None:
            from .neurosymbolic import RoleBoundaryGuard
            template = _load_role_template(args.trusted_role_template)
            if template.vocab_size != model.vocab_size:
                raise ValueError("trusted token role template has a different vocabulary size than the model")
            if not set(model.eos_token_ids).issubset(template.reserved_ids):
                raise ValueError("trusted token role template does not reserve every model EOS ID")
            ids = RoleBoundaryGuard.build_token_ids(
                args.system_ids, args.user_ids, template=template, policy=args.role_policy,
                max_tokens=model.max_position_embeddings - args.max_new_tokens,
            )
        input_ids = np.asarray([ids], dtype=np.int64)
        opts = {} if args.prefill_seed is None else {"prefill_seed": args.prefill_seed}
        output = model.generate(input_ids, max_new_tokens=args.max_new_tokens, do_sample=False, **opts)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    new_token_ids = output[0, input_ids.shape[1]:].tolist()
    if args.user_ids is None:
        # Preserve the legacy operator-trusted output shape.
        print(json.dumps({"token_ids": output[0].tolist(), "new_token_ids": new_token_ids}))
    else:
        # Do not echo the assembled prompt, which contains trusted system IDs.
        print(json.dumps({"new_token_ids": new_token_ids}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
