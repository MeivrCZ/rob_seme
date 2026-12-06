#!/usr/bin/env bash
# Builds the API documentation of final/ from the docstrings (Google style) with pdoc.
#
# Usage (from anywhere):
#     bash final/docs/build_docs.sh            # HTML into final/docs/api/ (open index.html)
#     bash final/docs/build_docs.sh --serve    # live preview on http://localhost:8080
#
# pdoc imports every module, so no module may run anything when imported (the scripts
# keep their work under `if __name__ == "__main__":`). pdoc is fetched by uv for this run
# only; it is not a dependency of the project.
set -euo pipefail
FINAL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$FINAL/.."  # the repository root: the uv environment
MODULES=(common perception planning execution simulation lab tools "$FINAL/run_solver.py")
ARGS=(-d google --footer-text "CRS93 variant D, final code")
export PYTHONPATH="$FINAL${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == "--serve" ]]; then
    exec uv run --with pdoc pdoc "${ARGS[@]}" "${MODULES[@]}"
fi
rm -rf "$FINAL/docs/api"
uv run --with pdoc pdoc "${ARGS[@]}" -o "$FINAL/docs/api" "${MODULES[@]}"
echo "API documentation: $FINAL/docs/api/index.html"
