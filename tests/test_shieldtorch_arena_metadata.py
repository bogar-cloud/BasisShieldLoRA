"""Pure Python checks for numeric metadata of the native tensor format."""

import json
from types import SimpleNamespace

import pytest
from shieldtorch import arena


_DIGEST = "01" * 32
_SOURCE = "ab" * 32


def _index(**kwargs):
    fields = {
        "arena_file": "weights.shield",
        "exact_byte_size": 20,
        "sha256": _DIGEST,
        "basis_source_sha256": None,
        "tensors": (arena.ArenaTensor(0, 0, 16, (2, 2)), arena.ArenaTensor(1, 16, 4, ())),
    }
    fields.update(kwargs)
    return arena.ArenaManifest(**fields)


def test_native_writer_metadata_can_add_explicit_basis():
    entries = [
        {"slot": 0, "offset": 0, "exact_byte_size": 16, "shape": [2, 2]},
        {"slot": 1, "offset": 16, "exact_byte_size": 4, "shape": [], "dtype": "float32"},
    ]
    index = arena.ArenaManifest.from_native_entries(
        "weights.shield", 20, _DIGEST, entries, basis_source_sha256=_SOURCE, basis_by_slot={0: "cayley-v1"}
    )
    assert index.tensor_entry(0).basis == "cayley-v1"
    assert index.tensor_entry(1).shape == ()
    assert index.tensor_entry(1).basis == "none"
    assert index.basis_source_sha256 == _SOURCE
    assert index.sha256 == _DIGEST
    assert arena.ArenaManifest.from_bytes(index.to_bytes()) == index
    assert arena.ArenaManifest.from_bytes(index.to_bytes()).to_bytes() == index.to_bytes()


@pytest.mark.parametrize("fields", [
    {"schema_version": True}, {"exact_byte_size": 21}, {"sha256": "AA" * 32},
    {"arena_file": "weights.safetensors"}, {"arena_file": "checkpoints/weights.shield"},
    {"basis_source_sha256": 9}, {"tensors": (arena.ArenaTensor(0, 0, 16, (4,)),)},
    {"tensors": (arena.ArenaTensor(0, 0, 16, (4,)), arena.ArenaTensor(1, 12, 4, (1,)))},
    {"tensors": (arena.ArenaTensor(0, 0, 16, (2, 2), basis="cayley-v1"),)},
])
def test_index_invalid_ordinary_metadata(fields):
    with pytest.raises(arena.ArenaManifestError):
        _index(**fields)


@pytest.mark.parametrize("fields", [
    {"slot": False}, {"offset": 3}, {"exact_byte_size": 12}, {"shape": (0, 2)},
    {"shape": (1 << 30, 1 << 30)}, {"dtype": "float64"}, {"basis": "unknown"},
])
def test_tensor_invalid_ordinary_metadata(fields):
    metadata = {"slot": 0, "offset": 0, "exact_byte_size": 16, "shape": (2, 2)}
    metadata.update(fields)
    with pytest.raises(arena.ArenaManifestError):
        arena.ArenaTensor(**metadata)


def test_manifest_rejects_non_schema_and_duplicate_fields():
    index = _index()
    document = json.loads(index.to_bytes())
    document["tensors"][0]["name"] = "untitled"
    for payload in [json.dumps(document).encode(), b'{"schema_version":1,' + index.to_bytes()[1:]]:
        with pytest.raises(arena.ArenaManifestError):
            arena.ArenaManifest.from_bytes(payload)


def test_load_dispatch_only_to_native(tmp_path, monkeypatch):
    index = _index()
    sentinel = object()
    recorded = []

    def load(*args):
        recorded.append(args)
        return sentinel

    def read_module(name):
        assert name == "shieldtorch._core"
        return SimpleNamespace(load_shield_arena=load)

    monkeypatch.setattr(arena.importlib, "import_module", read_module)
    assert index.load(tmp_path) is sentinel
    assert recorded == [(
        str(tmp_path / "weights.shield"), [
            {"slot": 0, "offset": 0, "exact_byte_size": 16, "shape": [2, 2], "dtype": "float32"},
            {"slot": 1, "offset": 16, "exact_byte_size": 4, "shape": [], "dtype": "float32"},
        ], 20, _DIGEST,
    )]
