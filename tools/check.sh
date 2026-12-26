#!/bin/bash
# tools/check.sh: proves every crate and then runs the parity tests. Fails if either does. PYTHON chooses the Python with
# scikit-learn, and any arguments go to pytest.
set -uo pipefail
cd "$(dirname "$0")/.."
bazel build //... || { echo "PROOFS FAILED"; exit 1; }
echo "PROOFS PASSED"
"${PYTHON:-python3}" -m pytest -q -p no:cacheprovider "${@:-parity}" || { echo "PARITY FAILED"; exit 1; }
echo "PARITY PASSED"
