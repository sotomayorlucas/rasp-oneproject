#!/usr/bin/env bash
# setup.sh — One-shot setup for Hailo-8L Benchmark Suite on RPi5
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "============================================"
echo " Hailo-8L Benchmark Suite — Full Setup"
echo "============================================"
echo

# Step 1: Check hardware
echo ">>> Step 1: Hardware diagnostic"
bash "$SCRIPT_DIR/scripts/check_hardware.sh"
echo

read -p "Continue with installation? (y/N) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 1
fi

# Step 2: Install everything
echo ">>> Step 2: Installing toolchain"
bash "$SCRIPT_DIR/scripts/install_hailo.sh"
echo

echo "============================================"
echo " Setup complete!"
echo " Activate venv: source venv/bin/activate"
echo "============================================"
