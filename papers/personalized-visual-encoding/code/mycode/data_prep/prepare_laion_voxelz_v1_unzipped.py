#!/usr/bin/env python3
"""Runtime wrapper that reads locally decompressed beta NIfTIs.

The production preprocessing module remains unchanged. This wrapper only
redirects ``beta_path`` to an equivalent uncompressed copy, which preserves
the NIfTI header, affine, dtype and array contents while avoiding repeated
gzip decompression during the response pass.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import prepare_laion_voxelz_v1 as production


def main() -> int:
    cache_root_value = os.environ.get("LAION_RAW_CACHE_ROOT")
    if not cache_root_value:
        raise RuntimeError("LAION_RAW_CACHE_ROOT is required")
    cache_root = Path(cache_root_value).resolve()
    original_beta_path = production.beta_path

    def cached_beta_path(func_dir: Path) -> Path:
        source = original_beta_path(func_dir)
        relative = source.relative_to(production.LAION_ROOT)
        cached = cache_root / relative
        if cached.suffix == ".gz":
            cached = cached.with_suffix("")
        if not cached.is_file():
            raise FileNotFoundError(f"Missing decompressed beta: {cached}")
        return cached

    production.beta_path = cached_beta_path
    old_argv = sys.argv
    try:
        sys.argv = [str(Path(production.__file__)), *sys.argv[1:]]
        return production.main()
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    raise SystemExit(main())
