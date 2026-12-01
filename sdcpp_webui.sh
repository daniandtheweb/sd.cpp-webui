#!/usr/bin/env bash
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
cd "$SCRIPT_DIR"

print_help() {
cat << EOF

Usage: ./sdcpp_webui.sh [options]

Options:
    -h or --help:            Show this help
    --server                 Enable stable-diffusion.cpp's server mode
    --listen:                Share sd.cpp-webui on your local network
    --share                  Share sd.cpp-webui online with a link
    --autostart:             Open the UI automatically
    --credentials:           Enable password protection using credentials.json
                             Expected format: {"username1": "password1", "username2": "password2"}
    --allow-insecure-dir:    Allows the usage of external or linked directories based on config.json
    --extensions             Enable extensions (asks before installing their requirements)

EOF
exit "${1:-0}"
}

for arg in "$@"; do
  case $arg in
    -h|--help)
      print_help
      ;;
    --server)
      SERVER_MODE=1
      ;;
    --listen|--share|--autostart|--credentials|--allow-insecure-dir|--extensions)
      ;;
    *)
      printf "Error: Unknown command parameter: %s\n" "$arg" >&2
      print_help 1
      ;;
  esac
done

if [ "$SERVER_MODE" = 1 ]; then
  if [ ! -x "sd-server" ] && ! command -v "sd-server" > /dev/null; then
    echo "Error: '--server' flag was used, but the 'sd-server' executable was not found or is not executable."
    echo "Please place the 'sd-server' executable in this folder or ensure it is in your PATH."
    exit 1
  fi
elif [ ! -x "sd-cli" ] && ! command -v "sd-cli" > /dev/null && \
   [ ! -x "sd" ] && ! command -v "sd" > /dev/null; then
  echo "Error: Neither 'sd-cli' nor 'sd' executables were found or they're not executable."
  echo "Please place the 'sd-cli' or 'sd' executable in this folder or ensure it is in your PATH."
  exit 1
fi

# One-time migration of the legacy environment name
if [ -d venv ] && [ ! -d .venv ]; then
    mv venv .venv
fi

# Prefer a system uv; otherwise install uv into the project's .venv
if command -v uv > /dev/null; then
    UV=uv
elif [ -x ".venv/bin/uv" ]; then
    UV=".venv/bin/uv"
else
    echo "uv was not found: creating .venv and installing uv in it..."
    if ! python3 -m venv .venv || ! .venv/bin/python -m pip install --disable-pip-version-check "uv==0.13.10"; then
        echo "Error: failed to set up uv."
        exit 1
    fi
    UV=".venv/bin/uv"
fi

# Sync the dependencies from uv.lock; a no-op when they are already
# installed. --inexact keeps extension-installed packages, --no-dev
# skips the dev group, --locked refuses to rewrite the lockfile.
echo "Syncing dependencies..."
if ! "$UV" sync --inexact --no-dev --locked; then
    echo "Error: failed to sync the dependencies."
    exit 1
fi

if [ $# -eq 0 ]; then
    printf "\nStarting the WebUI...\n\n"
else
    printf "\nStarting the WebUI with arguments: %s\n\n" "$*"
fi
".venv/bin/python" sdcpp_webui.py "$@"
