#!/bin/sh
# This PC's build (GNU toolchain, no C compiler): llvm-ar as dlltool for raw-dylib imports, and
# Python's own sqlite3.dll (FTS5) linked instead of compiling SQLite in. CI: cargo build --features bundled
set -e
export PATH="$HOME/.cargo/bin:$PATH"
PY_DLLS="$(python -c 'import sys, pathlib; print(pathlib.Path(sys.base_prefix) / "DLLs")')"
TOOLS="$HOME/.cargo/tools"
if [ ! -f "$TOOLS/llvm-dlltool.exe" ]; then
  mkdir -p "$TOOLS"
  cp "$(rustc --print sysroot)/lib/rustlib/x86_64-pc-windows-gnu/bin/llvm-ar.exe" "$TOOLS/llvm-dlltool.exe"
fi
export RUSTFLAGS="-C dlltool=$(cygpath -w "$TOOLS/llvm-dlltool.exe")"
export SQLITE3_LIB_DIR="$PY_DLLS"
cd "$(dirname "$0")" && cargo "$@"
