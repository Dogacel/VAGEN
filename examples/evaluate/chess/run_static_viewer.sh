#!/usr/bin/env bash
# Build the static HTML viewer for chess rollouts and serve it via http.server.
#
# Cold-start should be a few hundred ms — no Streamlit, no JS bundle, no
# WebSocket. Each navigation hit is one prebuilt HTML file plus the PNGs
# the browser caches on first load.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ROLLOUT_ROOT="${1:-"${VAGEN_REPO:-$REPO_ROOT}/eval_runs/chess"}"
PORT="${PORT:-8501}"

if [[ ! -d "$ROLLOUT_ROOT" ]]; then
    echo "Rollout root does not exist: $ROLLOUT_ROOT" >&2
    exit 1
fi

# 1) Generate the static HTML tree.
python3 examples/evaluate/chess/build_static_viewer.py --root "$ROLLOUT_ROOT"

# 2) Serve from the rollout root with a THREADED http server. The default
#    `python -m http.server` is single-threaded, so when a page loads
#    several chess PNGs in parallel through a tunnel (Modal/VS Code), the
#    second-through-Nth request stalls and Firefox aborts with
#    NS_BINDING_ABORTED. ThreadingHTTPServer hands each request to a
#    thread; tunnels are happy.
echo
echo "Serving $ROLLOUT_ROOT on port $PORT (threaded)"
echo "Open: http://<host>:$PORT/_viewer/index.html"
echo
cd "$ROLLOUT_ROOT"
exec python3 -c "
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
ThreadingHTTPServer(('0.0.0.0', $PORT), SimpleHTTPRequestHandler).serve_forever()
"
