#!/usr/bin/env bash
# Install the reference codes that docs/validation.md compares BForge with.
#
# They are not dependencies of BForge. Everything goes into .reference/, which git
# ignores. Running the script again installs only what is missing or is not at the
# version pinned here.
set -euo pipefail

cd "$(dirname "$0")/.."

# Section 4 of docs/validation.md.
SIMSOPT_VERSION=1.11.1
# Section 1 of docs/validation.md.
PROCESS_COMMIT=ab6f6ab7b19be51f7f8fab00b3c012729aa360c2
# Section 16 of docs/validation.md.
CFSPOPCON_VERSION=9.0.2
# cfspopcon 9.0.2 calls xarray.apply_ufunc with the argument output_sizes, which xarray
# 2026.12.0 does not take. This is the version of xarray of the lock file of cfspopcon at
# its tag v9.0.2.
CFSPOPCON_XARRAY_VERSION=2026.4.0
PYTHON_VERSION=3.12
REFERENCE=.reference
SIMSOPT_PYTHON=$REFERENCE/simsopt_env/bin/python
PROCESS_PYTHON=$REFERENCE/process_env/bin/python
CFSPOPCON_PYTHON=$REFERENCE/cfspopcon_env/bin/python
# The commit of PROCESS that is installed, written once its installation has succeeded.
PROCESS_STAMP=$REFERENCE/process_env/installed_commit

mkdir -p "$REFERENCE/papers"

# An interpreter can be there without its package, after an installation that failed,
# or with another version than the one pinned here. A package is therefore installed
# unless it imports at its pin, and not only where its interpreter is missing.
installed_simsopt_version() {
    "$SIMSOPT_PYTHON" -c "import simsopt; print(simsopt.__version__)" 2>/dev/null || true
}

if [ "$(installed_simsopt_version)" != "$SIMSOPT_VERSION" ]; then
    [ -x "$SIMSOPT_PYTHON" ] || uv venv --python "$PYTHON_VERSION" "$REFERENCE/simsopt_env"
    uv pip install --python "$SIMSOPT_PYTHON" "simsopt==$SIMSOPT_VERSION"
fi

if [ ! -d "$REFERENCE/PROCESS/.git" ]; then
    git clone https://github.com/ukaea/PROCESS "$REFERENCE/PROCESS"
fi
if ! git -C "$REFERENCE/PROCESS" cat-file -e "$PROCESS_COMMIT^{commit}" 2>/dev/null; then
    git -C "$REFERENCE/PROCESS" fetch --quiet origin
fi
git -C "$REFERENCE/PROCESS" checkout --quiet "$PROCESS_COMMIT"

installed_process_commit() {
    if "$PROCESS_PYTHON" -c "import process" 2>/dev/null; then
        cat "$PROCESS_STAMP" 2>/dev/null || true
    fi
}

if [ "$(installed_process_commit)" != "$PROCESS_COMMIT" ]; then
    [ -x "$PROCESS_PYTHON" ] || uv venv --python "$PYTHON_VERSION" "$REFERENCE/process_env"
    rm -f "$PROCESS_STAMP"
    uv pip install --python "$PROCESS_PYTHON" --reinstall-package process "$REFERENCE/PROCESS"
    echo "$PROCESS_COMMIT" > "$PROCESS_STAMP"
fi

installed_cfspopcon_versions() {
    "$CFSPOPCON_PYTHON" -c "from importlib.metadata import version; import cfspopcon; print(version('cfspopcon'), version('xarray'))" 2>/dev/null || true
}

if [ "$(installed_cfspopcon_versions)" != "$CFSPOPCON_VERSION $CFSPOPCON_XARRAY_VERSION" ]; then
    [ -x "$CFSPOPCON_PYTHON" ] || uv venv --python "$PYTHON_VERSION" "$REFERENCE/cfspopcon_env"
    uv pip install --python "$CFSPOPCON_PYTHON" "cfspopcon==$CFSPOPCON_VERSION" \
        "xarray==$CFSPOPCON_XARRAY_VERSION"
fi

echo "SIMSOPT $SIMSOPT_VERSION: $SIMSOPT_PYTHON"
echo "PROCESS $PROCESS_COMMIT: $PROCESS_PYTHON"
echo "cfspopcon $CFSPOPCON_VERSION: $CFSPOPCON_PYTHON"
