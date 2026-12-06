#!/usr/bin/env python3
"""Build helper for the C++17 AVX2+FMA native benchmarks and heterogeneous operator object file.

Compiles all C++17 targets into `cuda_native_kernels/native_cpp_suite/build/` (gitignored)
with `-fdebug-prefix-map` so DWARF source paths remain portable and relative.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cuda_native_kernels.run_native_suite import compile_native_cpp_suite  # noqa: E402


def main() -> int:
    artifacts = compile_native_cpp_suite()
    print("[build_native] Built C++17 native targets:")
    for key, path in sorted(artifacts.items()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        print(f"  - {key:10s}: {path.relative_to(REPO_ROOT)} ({path.stat().st_size} bytes, sha256={digest}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
