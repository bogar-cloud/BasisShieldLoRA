"""Verify the offline vocabulary row layout and its checked bundle metadata."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from shieldtorch.arena import ArenaManifest
from shieldtorch.manifest import BundleManifest
from shieldtorch.pack_qwen2 import pack_qwen2
from shieldtorch.pack_weights import WeightPackingError
from test_shieldtorch_qwen_pack import _make_snapshot, _require_core, np, st

pytestmark = pytest.mark.skipif(os.name != "posix", reason="packing accepts only POSIX private key files")

_KEY = bytes(range(32))
_DIGEST = "c1" * 32
_EMBED = "model.embed_tokens.weight"
_HEAD = "lm_head.weight"


def _key_file(root: Path, name: str = "key.bin", value: bytes = _KEY) -> Path:
    key = root / name
    with os.fdopen(os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(value)
    return key


def _snapshot(root: Path, tied: bool) -> dict:
    state = _make_snapshot(root, config={"tie_word_embeddings": tied}, weights=False)
    state[_EMBED] = np.arange(32, dtype=np.float32).reshape(8, 4) / 32
    # Also exercise a duplicate source head for a tied checkpoint so the
    # duplicate is checked and elided before the shared slot is permuted.
    state[_HEAD] = state[_EMBED].copy() if tied else (state[_EMBED] + 1)
    st.save_file(state, root / "model.safetensors")
    return state


def _read_bundle(path: Path):
    data = (path / "weights.shield").read_bytes()
    arena = ArenaManifest.from_bytes((path / "arena.json").read_bytes())
    graph = json.loads((path / "native_config.json").read_bytes())
    bundle = BundleManifest.from_bytes((path / "bundle_manifest.json").read_bytes())
    bundle.verify(path, required_paths=("weights.shield", "arena.json", "native_config.json"))

    def tensor(slot: int):
        desc = arena.tensor_entry(slot)
        return np.frombuffer(data, dtype=np.dtype(desc.dtype).newbyteorder("<"),
                             count=int(np.prod(desc.shape)), offset=desc.offset).reshape(desc.shape)

    return arena, graph, tensor


@pytest.mark.parametrize(("tied", "dtype"), [(True, "float16"), (False, "float32")])
def test_pack_vocab_rows_exactly_once_and_keep_token_ids_logical(tmp_path, tied, dtype):
    _require_core()
    from shieldtorch import _core

    snap, dest = tmp_path / "source", tmp_path / "packed"
    state = _snapshot(snap, tied)
    pack_qwen2(snap, dest, dtype=dtype, vocab_key_file=_key_file(tmp_path), vocab_source_digest_hex=_DIGEST)
    arena, graph, tensor = _read_bundle(dest)
    order = _core._qwen2_vocab_permutation(8, _KEY, _DIGEST)
    assert not np.array_equal(order, np.arange(8))
    assert graph["eos_token_id"] == 5
    assert graph["vocab_layout"] == {
        "algorithm": "hmac-sha256-fisher-yates-v1",
        "source_manifest_sha256": _DIGEST,
        "key_tag": _core._qwen2_vocab_key_tag(8, _KEY, _DIGEST),
    }
    embed_slot, head_slot = graph["embedding_slot"], graph["lm_head_slot"]
    assert (embed_slot == head_slot) == tied
    assert len(arena.tensors) == len(state) - int(tied)
    np.testing.assert_array_equal(tensor(embed_slot)[order], state[_EMBED].astype(dtype))
    np.testing.assert_array_equal(tensor(head_slot)[order], state[_HEAD].astype(dtype))
    np.testing.assert_array_equal(tensor(graph["norm_slot"]), state["model.norm.weight"].astype(dtype))


def test_vocab_reindex_commutes_with_untied_head_projection_basis(tmp_path):
    _require_core()
    from shieldtorch import _core

    snap = tmp_path / "source"
    _snapshot(snap, False)
    key_file = _key_file(tmp_path)
    basis = dict(linear_names=[_HEAD], basis_key_file=key_file, source_digest_hex="ee" * 32)
    base, shuffled = tmp_path / "basis", tmp_path / "combined"
    pack_qwen2(snap, base, **basis)
    pack_qwen2(snap, shuffled, vocab_key_file=key_file, vocab_source_digest_hex=_DIGEST, **basis)
    plain_arena, plain_graph, plain_tensor = _read_bundle(base)
    shuffled_arena, shuffled_graph, shuffled_tensor = _read_bundle(shuffled)
    order = _core._qwen2_vocab_permutation(8, _KEY, _DIGEST)
    assert "vocab_layout" not in plain_graph
    head_slot = shuffled_graph["lm_head_slot"]
    np.testing.assert_array_equal(shuffled_tensor(head_slot)[order], plain_tensor(plain_graph["lm_head_slot"]))
    assert shuffled_arena.basis_source_sha256 == plain_arena.basis_source_sha256 == "ee" * 32
    assert shuffled_arena.tensor_entry(head_slot).basis == "cayley-v1"

    wrong_file = _key_file(tmp_path, "other.bin", bytes(reversed(_KEY)))
    output = tmp_path / "inconsistent"
    with pytest.raises(WeightPackingError, match="same operator key"):
        pack_qwen2(snap, output, vocab_key_file=wrong_file, vocab_source_digest_hex=_DIGEST, **basis)
    assert not output.exists()


def test_invalid_vocab_options_fail_before_weights_and_publish(tmp_path):
    snap = tmp_path / "source"
    _make_snapshot(snap, weights=False)
    out = tmp_path / "out"
    key = _key_file(tmp_path)
    for opts in (
        {"vocab_key_file": key},
        {"vocab_source_digest_hex": _DIGEST},
        {"vocab_key_file": key, "vocab_source_digest_hex": _DIGEST.upper()},
    ):
        with pytest.raises(WeightPackingError, match="private key file and a lowercase pre-pack SHA-256"):
            pack_qwen2(snap, out, **opts)
    key.chmod(0o644)
    with pytest.raises(WeightPackingError, match="vocabulary key file must have no group or other permissions"):
        pack_qwen2(snap, out, vocab_key_file=key, vocab_source_digest_hex=_DIGEST)
    assert not out.exists()


def test_generic_pack_weights_cli_has_explicit_qwen2_mode(tmp_path):
    _require_core()
    snap, out = tmp_path / "source", tmp_path / "packed"
    _snapshot(snap, True)
    cli = Path(__file__).resolve().parents[1] / "scripts" / "pack_weights.py"
    result = subprocess.run(
        [sys.executable, "-B", str(cli), "qwen2", str(snap), "--output", str(out),
         "--vocab-key-file", str(_key_file(tmp_path)), "--vocab-source-sha256", _DIGEST],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert result.stdout.strip() == str(out / "bundle_manifest.json")
    _, graph, _ = _read_bundle(out)
    assert graph["vocab_layout"]["source_manifest_sha256"] == _DIGEST
