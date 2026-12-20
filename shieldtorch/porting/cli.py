"""Statically port a supported model script and inventory a staged bundle.

This tool does not run the input or the generated model script. It writes
new files only and does not sign the resulting manifest.
"""

from __future__ import annotations

import argparse
import ast
import io
import os
import stat
import sys
import tokenize
from pathlib import Path
from typing import Sequence

from shieldtorch.manifest import BundleManifest

from .hooks import wrap_entry_points
from .imports import PortingError, rewrite_torch_imports
from .inventory import discover_required_paths
from .native_ast import rewrite_native_imports

_MAX_SOURCE_BYTES = 8 * 1024 * 1024


def _absolute_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).absolute()
    if ".." in path.parts:
        raise PortingError("paths cannot contain '..' components")
    return path


def _output_path(value: str | os.PathLike[str], root: Path, suffix: str) -> Path:
    path = _absolute_path(value)
    if path == root or not path.is_relative_to(root) or path.suffix != suffix:
        raise PortingError(f"expected a new {suffix} file inside the bundle root: {path}")
    if path.parent.resolve(strict=True) != path.parent or not path.parent.is_dir():
        raise PortingError(f"output directory must be a real directory, not a symlink: {path.parent}")
    try:
        path.lstat()
    except FileNotFoundError:
        return path
    raise FileExistsError(f"refusing to overwrite: {path}")


def _read_source(path: Path) -> str:
    if path.suffix != ".py":
        raise PortingError("source must be a Python .py file")
    if not stat.S_ISREG(path.lstat().st_mode):
        raise PortingError("source must be a regular file, not a symlink")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise PortingError("source must be a regular file")
        data = stream.read(_MAX_SOURCE_BYTES + 1)
    if len(data) > _MAX_SOURCE_BYTES:
        raise PortingError("source exceeds the 8 MiB limit")
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    return data.decode(encoding)


def _write_new(path: Path, data: bytes, created: list[tuple[Path, int, int]]) -> None:
    with path.open("xb") as stream:
        info = os.fstat(stream.fileno())
        created.append((path, info.st_dev, info.st_ino))
        stream.write(data)


def _cleanup(created: list[tuple[Path, int, int]]) -> None:
    for path, dev, ino in reversed(created):
        try:
            now = path.lstat()
            if (now.st_dev, now.st_ino) == (dev, ino):
                path.unlink()
        except OSError:
            # Do not mask the error that interrupted conversion.
            pass


def convert_source(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    bundle_root: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str],
    *,
    init_name: str = "build_model",
    prompt_name: str = "handle_prompt",
    native: bool = False,
) -> BundleManifest:
    """Convert source and record new output among a staged bundle's members.

    Output directories must already exist inside the selected root, without
    symlink components. Paths are interpreted relative to the caller's current
    working directory. Callers control and keep the staging directory stable
    while conversion is running. ``native=True`` selects the explicit
    local native model profiles instead of the legacy PyTorch façade.
    """
    src = _absolute_path(source)
    root = _absolute_path(bundle_root)
    if root.resolve(strict=True) != root or not root.is_dir():
        raise PortingError("bundle root must be a real directory, not a symlink")
    dest = _output_path(output, root, ".py")
    manifest_dest = _output_path(manifest_path, root, ".json")

    tree = ast.parse(_read_source(src), filename=str(src), type_comments=True)
    tree = rewrite_native_imports(tree, init_name=init_name) if native else rewrite_torch_imports(tree)
    tree = wrap_entry_points(tree, init_name=init_name, prompt_name=prompt_name)
    ast.fix_missing_locations(tree)
    converted = ast.unparse(tree) + "\n"
    compile(converted, str(dest), "exec", dont_inherit=True)

    created: list[tuple[Path, int, int]] = []
    try:
        _write_new(dest, converted.encode("utf-8"), created)
        required = discover_required_paths(
            root,
            source_paths=(dest.relative_to(root).as_posix(),),
            manifest_path=manifest_dest.relative_to(root).as_posix(),
        )
        manifest = BundleManifest.from_root(root, required)
        _write_new(manifest_dest, manifest.to_bytes(), created)
    except BaseException:
        _cleanup(created)
        raise
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trusted Python source to statically convert")
    parser.add_argument("--output", required=True, type=Path, help="new .py path under --bundle-root")
    parser.add_argument("--bundle-root", required=True, type=Path, help="existing staged bundle directory")
    parser.add_argument("--manifest", required=True, type=Path, help="new .json path under --bundle-root")
    parser.add_argument("--init-name", default="build_model", help="explicit synchronous model initializer")
    parser.add_argument("--prompt-name", default="handle_prompt", help="explicit synchronous prompt handler")
    parser.add_argument(
        "--native", action="store_true",
        help="use supported local native models (Qwen2 CPU/CUDA or legacy CPU); no PyTorch fallback",
    )
    args = parser.parse_args(argv)
    try:
        convert_source(
            args.source, args.output, args.bundle_root, args.manifest,
            init_name=args.init_name, prompt_name=args.prompt_name, native=args.native,
        )
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"shieldtorch porting failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
