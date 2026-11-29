#!/usr/bin/env bash
# Install the reference codes that docs/validation.md compares BForge with.
#
# They are not dependencies of BForge. Everything goes into .reference/, which git
# ignores. Running the script again keeps what is already there.
set -euo pipefail

cd "$(dirname "$0")/.."

# Section 4 of docs/validation.md.
SIMSOPT_VERSION=1.11.1
# Section 1 of docs/validation.md.
PROCESS_COMMIT=ab6f6ab7b19be51f7f8fab00b3c012729aa360c2
PYTHON_VERSION=3.12
REFERENCE=.reference

mkdir -p "$REFERENCE/papers"

if [ ! -x "$REFERENCE/simsopt_env/bin/python" ]; then
    uv venv --python "$PYTHON_VERSION" "$REFERENCE/simsopt_env"
    uv pip install --python "$REFERENCE/simsopt_env/bin/python" "simsopt==$SIMSOPT_VERSION"
fi

if [ ! -d "$REFERENCE/PROCESS/.git" ]; then
    git clone https://github.com/ukaea/PROCESS "$REFERENCE/PROCESS"
fi
git -C "$REFERENCE/PROCESS" checkout --quiet "$PROCESS_COMMIT"

if [ ! -x "$REFERENCE/process_env/bin/python" ]; then
    uv venv --python "$PYTHON_VERSION" "$REFERENCE/process_env"
    uv pip install --python "$REFERENCE/process_env/bin/python" "$REFERENCE/PROCESS"
fi

echo "SIMSOPT $SIMSOPT_VERSION: $REFERENCE/simsopt_env/bin/python"
echo "PROCESS $PROCESS_COMMIT: $REFERENCE/process_env/bin/python"
