"""Functional tests of scoped bundle discovery; the fixtures are never loaded."""

import hashlib
import json

import pytest

from shieldtorch.manifest import BundleIntegrityError, BundleManifest, BundleManifestError
from shieldtorch.porting.inventory import discover_required_paths


def _put(root, name, data=b""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _staged(root):
    _put(root, "shieldtorch/__init__.py", b"VALUE = 1\n")
    _put(root, "config.json", b"{}")


def test_staged_inventory_is_sorted_and_combines_runtime_metadata_weights_and_generated_source(tmp_path):
    _staged(tmp_path)
    _put(tmp_path, "shieldtorch/nn/layers.py", b"# module\n")
    _put(tmp_path, "shieldtorch/__pycache__/stale.py", b"# cache\n")
    _put(tmp_path, ".git/cache.json", b"{}")
    _put(tmp_path, "tokenizer.json", b"{}")
    _put(tmp_path, "unrelated.md", b"not part of the bundle")
    _put(tmp_path, "bundle/manifest.json", b"{}")
    weights = b"\x00\x80\xff\n"
    _put(tmp_path, "model.safetensors", weights)
    _put(tmp_path, "build/converted.py", b"class Toy: pass\n")

    paths = discover_required_paths(tmp_path, source_paths=("build/converted.py",), manifest_path="bundle/manifest.json")
    assert paths == (
        "build/converted.py", "config.json", "model.safetensors", "shieldtorch/__init__.py",
        "shieldtorch/nn/layers.py", "tokenizer.json",
    )
    manifest = BundleManifest.from_root(tmp_path, paths)
    weight_entry = next(entry for entry in manifest.files if entry.path == "model.safetensors")
    assert weight_entry.exact_byte_size == len(weights)
    assert weight_entry.sha256 == hashlib.sha256(weights).hexdigest()
    assert manifest.to_bytes() == BundleManifest.from_root(tmp_path, paths).to_bytes()


def test_nested_hf_index_resolves_shards_relative_to_index_and_deduplicates_names(tmp_path):
    _staged(tmp_path)
    index = {"metadata": {"total_size": 9}, "weight_map": {
        "first": "parts/model-00001-of-00002.safetensors",
        "second": "model-00002-of-00002.safetensors",
        "third": "parts/model-00001-of-00002.safetensors",
    }}
    _put(tmp_path, "weights/model.safetensors.index.json", json.dumps(index).encode())
    paths = discover_required_paths(tmp_path)
    assert paths[-3:] == (
        "weights/model-00002-of-00002.safetensors", "weights/model.safetensors.index.json",
        "weights/parts/model-00001-of-00002.safetensors",
    )
    with pytest.raises(FileNotFoundError, match="model-00002-of-00002.safetensors"):
        BundleManifest.from_root(tmp_path, paths)
    _put(tmp_path, paths[-3], b"second")
    _put(tmp_path, paths[-1], b"first")
    assert len(BundleManifest.from_root(tmp_path, discover_required_paths(tmp_path)).files) == 5


@pytest.mark.parametrize("data", [b"{", b"{}", b'{"weight_map":{"layer":3}}'])
def test_invalid_weight_index_has_explicit_inventory_error(tmp_path, data):
    _staged(tmp_path)
    _put(tmp_path, "model.safetensors.index.json", data)
    with pytest.raises(BundleManifestError, match="bundle paths|weight index"):
        discover_required_paths(tmp_path)


def test_missing_required_package_config_and_weights_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="shieldtorch"):
        discover_required_paths(tmp_path)
    _put(tmp_path, "shieldtorch/__init__.py")
    with pytest.raises(FileNotFoundError, match="config.json"):
        discover_required_paths(tmp_path)
    _put(tmp_path, "config.json", b"{}")
    with pytest.raises(FileNotFoundError, match="weight"):
        discover_required_paths(tmp_path)


def test_generated_source_is_explicit_and_needs_to_exist_before_manifest_creation(tmp_path):
    _staged(tmp_path)
    _put(tmp_path, "pytorch_model.bin", b"weights")
    paths = discover_required_paths(tmp_path, source_paths=["converted.py"])
    assert "converted.py" in paths
    with pytest.raises(FileNotFoundError, match="converted.py"):
        BundleManifest.from_root(tmp_path, paths)
    with pytest.raises(BundleManifestError, match="separate JSON file"):
        discover_required_paths(tmp_path, manifest_path="config.json")


def test_staging_rejects_symlink_instead_of_reading_unstaged_member(tmp_path):
    _staged(tmp_path)
    target = _put(tmp_path, "opaque.source", b"fixture")
    try:
        (tmp_path / "model.safetensors").symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable")
    with pytest.raises(BundleIntegrityError, match="regular copy"):
        discover_required_paths(tmp_path)
