# Vendored code

## `gguf/` — llama.cpp's `gguf-py` package

| | |
|---|---|
| Upstream | https://github.com/ggml-org/llama.cpp, folder `gguf-py/gguf/` |
| Pinned to | tag **`b12973`** (commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`), the llama.cpp release the DGX Spark runs |
| Fetched | 2026-12-21, file by file from `https://raw.githubusercontent.com/ggml-org/llama.cpp/b12973/gguf-py/gguf/<file>` |
| License | MIT, see `gguf/LICENSE` (copied from `gguf-py/LICENSE` at the same tag) |

**Why a pinned copy instead of `pip install gguf`.** The PyPI release lags llama.cpp. When a GGUF uses a ggml type
or metadata key newer than the installed package knows (`F8_E4M3`, `NVFP4`, `Q1_0`, `Q2_0`, the `ple.*` / `engram.*`
keys and `engram_*` / `ple_*` tensors of the newest architectures), the PyPI `GGUFReader` raises
`ValueError: <n> is not a valid GGMLQuantizationType` and Periscope can't even read the file's header. Pinning the
same release the Spark's llama.cpp runs means Periscope reads exactly what that llama.cpp writes and loads.

**How it's used.** `periscope.gguf_io.import_gguf()` imports this copy first and falls back to the installed `gguf`
package if this one can't be imported (for example if PyYAML, which `metadata.py` needs, is missing — the PyPI
package needs it too). `periscope.gguf_io.GGUF_SOURCE` says which one was loaded.

**What was copied.** The library modules only: `__init__.py constants.py gguf_reader.py gguf_writer.py lazy.py
metadata.py quants.py tensor_mapping.py utility.py vocab.py py.typed`. Left out: `gguf.py` (a shim that re-imports
the *top-level* `gguf` package, which would load the installed copy) and `scripts/` (command-line tools, one of
which needs PySide6; none are imported by the library).

**Local changes** (each marked with a `# periscope:` comment), so the copy never silently mixes in the installed
package:

1. `gguf_reader.py`: `from gguf.constants import (...)` → `from .constants import (...)`
2. `metadata.py`: `import gguf` → `from .. import gguf`
3. `vocab.py`: `import gguf` → `from .. import gguf`

Nothing else is changed.

**To update** to another llama.cpp release: fetch the same files at the new tag, re-apply the three edits above
(`grep -rn "^import gguf\|^from gguf" gguf/` must print nothing), update the tag and commit in this file, and run
`engine/tests/fingerprint_test.py` and `engine/tests/strands_test.py`.
