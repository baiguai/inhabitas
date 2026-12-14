#!/bin/bash
# Starts the local AI agent chat. Optionally takes a data directory and/or a
# model name; everything else is configured inside main.py or saved from the
# ':model' command.
set -e

# Where session memory lives. By default that is the directory you launch from,
# but you can name any directory instead, so one copy of this script can serve
# several memory locations:
#
#   ./run.sh                          memory in the current directory
#   ./run.sh /path/to/memories        memory in /path/to/memories
#   ./run.sh -d /path/to/memories     same, explicit
#   ./run.sh -d coding_ai_memory      use the coding agent prompt profile
#   AGENT_DATA_DIR=/path ./run.sh     same, via the environment
#
# A first argument that looks like a path (an existing directory, or one
# starting with /, ./, ../ or ~) is treated as the data directory. Anything
# else is passed through to main.py as a model name.
LAUNCH_DIR="$PWD"
# File tools (':io on') are confined to this directory even though the script
# changes into its own folder before starting Python.
export AGENT_WORK_DIR="${AGENT_WORK_DIR:-$LAUNCH_DIR}"
DATA_DIR="$LAUNCH_DIR"
DATA_DIR_SET=0

args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    -d|--dir)
      if [ "$#" -lt 2 ]; then
        echo "[agent] $1 needs a directory path." >&2
        exit 2
      fi
      DATA_DIR="$2"; DATA_DIR_SET=1; shift 2 ;;
    --dir=*)
      DATA_DIR="${1#*=}"; DATA_DIR_SET=1; shift ;;
    --)
      shift; args+=("$@"); break ;;
    *)
      if [ "$DATA_DIR_SET" -eq 0 ] && {
           [ -d "$1" ] || case "$1" in /*|./*|../*|~*) true ;; *) false ;; esac
         }; then
        DATA_DIR="$1"; DATA_DIR_SET=1; shift
      else
        args+=("$1"); shift
      fi ;;
  esac
done

# Environment variable is a fallback when no directory was given on the
# command line; an explicit argument always wins.
if [ "$DATA_DIR_SET" -eq 0 ] && [ -n "${AGENT_DATA_DIR:-${PLAYER0_DATA_DIR:-}}" ]; then
  DATA_DIR="${AGENT_DATA_DIR:-$PLAYER0_DATA_DIR}"
  DATA_DIR_SET=1
fi

# Expand a leading ~ and make the path absolute without requiring it to exist.
case "$DATA_DIR" in
  "~") DATA_DIR="$HOME" ;;
  "~/"*) DATA_DIR="$HOME/${DATA_DIR#~/}" ;;
esac
DATA_DIR="$(realpath -m "$DATA_DIR")"
mkdir -p "$DATA_DIR"

cd "$(dirname "$0")"

# --- Python venv ------------------------------------------------------------
if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ -s requirements.txt ]; then
  pip install --quiet --break-system-packages --upgrade pip
  pip install --quiet --break-system-packages -r requirements.txt
fi

# --- Textual (the full-screen interface) ------------------------------------
# main.py's TUI needs Textual 2.0 or newer (mouse text selection and copy).
# This installs it if it is missing and upgrades it if an older copy is in the
# venv. Without Textual, main.py falls back to the plain CLI, so a failed
# install (for example, offline) is only a warning.
if ! python3 -c 'import sys; from importlib.metadata import version; sys.exit(0 if int(version("textual").split(".")[0]) >= 2 else 1)' 2>/dev/null; then
  echo "[agent] Installing Textual for the full-screen interface..."
  if ! pip install --quiet --break-system-packages "textual>=2.0"; then
    echo "[agent] Could not install Textual; falling back to the plain CLI."
  fi
fi

# Optional: lets the F2/F3 copy keys reach the system clipboard in terminals
# that lack OSC 52 support. Best effort only.
python3 -c 'import pyperclip' 2>/dev/null || pip install --quiet --break-system-packages pyperclip 2>/dev/null || true

# --- Ollama -----------------------------------------------------------------
OLLAMA_BIN="$(command -v ollama || true)"
if [ -z "$OLLAMA_BIN" ]; then
  echo "[agent] Ollama is not installed."
  echo "[agent] Install it from https://ollama.com then run this again."
  exit 1
fi

# A healthy server answers /api/tags with HTTP 200 and a "models" list. A
# server that is running but cannot write its model directory returns HTTP 500
# with an "error" object, so checking only that the port answers is not enough.
server_ok() {
  local body status
  body="$(curl -s --max-time 3 "http://$1/api/tags" 2>/dev/null)" || return 1
  [ -n "$body" ] || return 1
  case "$body" in *'"error"'*) return 1 ;; esac
  case "$body" in *'"models"'*) return 0 ;; esac
  return 1
}

port_free() {
  ! (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

# Private server started by this script, so it can be shut down on exit.
PRIVATE_PID=""
cleanup() {
  if [ -n "$PRIVATE_PID" ]; then
    kill "$PRIVATE_PID" 2>/dev/null || true
    wait "$PRIVATE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Models go somewhere this user can always write. Ollama's packaged default is
# under /usr/share, which is not writable without root, so a fresh install or a
# removed data directory would otherwise fail on the first pull.
MODELS_DIR="${AGENT_OLLAMA_MODELS:-${PLAYER0_OLLAMA_MODELS:-$HOME/.local/share/ollama/models}}"
mkdir -p "$MODELS_DIR" 2>/dev/null || true

HOST="${OLLAMA_HOST:-http://localhost:11434}"
HOST_ADDR="${HOST#http://}"
HOST_ADDR="${HOST_ADDR#https://}"
HOST_ADDR="${HOST_ADDR%/}"

if server_ok "$HOST_ADDR"; then
  export OLLAMA_HOST="$HOST"
else
  echo "[agent] No working Ollama found at $HOST."
  echo "[agent] Starting a private Ollama just for this session instead."
  # Clear any log left over from an earlier run so errors shown are current.
  : > /tmp/agent-ollama.log 2>/dev/null || true

  PORT=11434
  while [ "$PORT" -lt 11500 ]; do
    if port_free "$PORT"; then break; fi
    PORT=$((PORT + 1))
  done

  OLLAMA_MODELS="$MODELS_DIR" OLLAMA_HOST="127.0.0.1:$PORT" \
    "$OLLAMA_BIN" serve > /tmp/agent-ollama.log 2>&1 &
  PRIVATE_PID=$!
  export OLLAMA_HOST="http://127.0.0.1:$PORT"

  READY=0
  for _ in $(seq 1 60); do
    if server_ok "127.0.0.1:$PORT"; then READY=1; break; fi
    if ! kill -0 "$PRIVATE_PID" 2>/dev/null; then break; fi
    sleep 0.5
  done

  if [ "$READY" -ne 1 ]; then
    echo "[agent] The private Ollama did not come up. Last output:"
    tail -n 10 /tmp/agent-ollama.log 2>/dev/null || true
    echo "[agent] Models will be stored in $MODELS_DIR"
    exit 1
  fi
  echo "[agent] Private Ollama ready on port $PORT (models in $MODELS_DIR)"
fi

# A brand-new install (or cleared data directory) has a healthy server but no
# models. That is fine: main.py downloads the chosen model on first run.
if curl -s --max-time 3 "$OLLAMA_HOST/api/tags" 2>/dev/null | grep -q '"models":\[\]'; then
  echo "[agent] No models installed yet. The first launch will download one"
  echo "[agent] (default is about 2 GB), so it can take a few minutes."
fi

# --- Chat -------------------------------------------------------------------
# The model itself is resolved and fetched by main.py, which knows the full
# precedence: command line, then AGENT_MODEL, then the saved ':model'
# choice, then the built-in default.
python3 main.py --data-dir="$DATA_DIR" "${args[@]}"
