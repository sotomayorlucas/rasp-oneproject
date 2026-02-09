#!/usr/bin/env bash
# install_hailo.sh — Instalación completa del toolchain Hailo + ML en RPi5
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }

echo "========================================="
echo " Hailo-8L + ML Toolchain Installer"
echo " RPi5 — $(date)"
echo "========================================="
echo

# -------------------------------------------
# Step 1: System packages
# -------------------------------------------
info "Step 1/6: Installing system dependencies..."
sudo apt update
sudo apt install -y \
    pciutils \
    python3-venv \
    python3-dev \
    build-essential \
    cmake \
    libhdf5-dev \
    libatlas-base-dev \
    libjpeg-dev \
    libpng-dev \
    libffi-dev \
    git \
    curl \
    wget \
    jq

# -------------------------------------------
# Step 2: HailoRT
# -------------------------------------------
info "Step 2/6: Installing HailoRT and firmware..."

# Check if hailo-all metapackage is available
if apt-cache show hailo-all &>/dev/null; then
    sudo apt install -y hailo-all
    info "hailo-all metapackage installed"
else
    warn "hailo-all not in apt repos — attempting individual packages"
    # Try individual packages
    for pkg in hailort hailo-firmware hailo-tappas-core; do
        if apt-cache show "$pkg" &>/dev/null; then
            sudo apt install -y "$pkg"
            info "$pkg installed"
        else
            warn "$pkg not available in apt repos"
        fi
    done

    # If nothing worked, try Hailo's official repo
    if ! command -v hailortcli &>/dev/null; then
        warn "HailoRT not installed via apt. You may need to add Hailo's apt repository."
        echo "  See: https://hailo.ai/developer-zone/"
        echo "  Or use the pi-ai-kit-ubuntu setup: /home/lkz/pi-ai-kit-ubuntu/"
    fi
fi

# Verify
if command -v hailortcli &>/dev/null; then
    info "hailortcli version: $(hailortcli --version 2>/dev/null || echo 'installed')"
else
    warn "hailortcli not available after installation"
fi

# -------------------------------------------
# Step 3: Python virtual environment
# -------------------------------------------
info "Step 3/6: Setting up Python virtual environment..."
VENV_DIR="$PROJECT_DIR/venv"

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR" --system-site-packages
    info "Created venv at $VENV_DIR"
else
    info "Venv already exists at $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip setuptools wheel

# -------------------------------------------
# Step 4: Python ML dependencies
# -------------------------------------------
info "Step 4/6: Installing Python ML dependencies..."
pip install -r "$PROJECT_DIR/requirements.txt"

# -------------------------------------------
# Step 5: PyTorch (CPU, for ONNX model generation)
# -------------------------------------------
info "Step 5/6: Installing PyTorch (CPU-only for ARM64)..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu 2>/dev/null || {
    warn "PyTorch CPU wheel not found for this platform. Trying pip default..."
    pip install torch torchvision torchaudio || {
        warn "PyTorch installation failed. ONNX model generation will need manual ONNX creation."
        warn "You can try building from source or using a pre-built wheel for aarch64."
    }
}

# -------------------------------------------
# Step 6: Docker + QEMU for DFC (x86_64 emulation)
# -------------------------------------------
info "Step 6/6: Setting up Docker + QEMU for Hailo DFC..."

if ! command -v docker &>/dev/null; then
    sudo apt install -y docker.io
    sudo systemctl enable --now docker
    sudo usermod -aG docker "$USER"
    info "Docker installed. You may need to log out and back in for group membership."
else
    info "Docker already installed"
fi

# QEMU user static for x86_64 emulation on ARM
if ! dpkg -l | grep -q qemu-user-static; then
    sudo apt install -y qemu-user-static binfmt-support
    info "QEMU user-static installed"
else
    info "QEMU user-static already installed"
fi

# Register QEMU binfmt
sudo docker run --rm --privileged multiarch/qemu-user-static --reset -p yes 2>/dev/null || {
    warn "Could not register QEMU binfmt handlers. Docker x86_64 emulation may not work."
}

# Build DFC Docker image if Dockerfile exists
DFC_DOCKERFILE="$PROJECT_DIR/docker/Dockerfile.dfc"
if [ -f "$DFC_DOCKERFILE" ]; then
    info "Building DFC Docker image (this may take a while with QEMU emulation)..."
    docker build -t hailo-dfc -f "$DFC_DOCKERFILE" "$PROJECT_DIR/docker/" || {
        warn "DFC Docker build failed. You may need to pull a pre-built image."
    }
else
    warn "DFC Dockerfile not found at $DFC_DOCKERFILE — skipping Docker build"
fi

echo
echo "========================================="
info "Installation complete!"
echo "========================================="
echo
echo "Next steps:"
echo "  1. Activate venv:  source $VENV_DIR/bin/activate"
echo "  2. Check hardware:  bash $SCRIPT_DIR/check_hardware.sh"
echo "  3. Run benchmarks:  python $PROJECT_DIR/benchmarks/operator_bench.py"
echo
echo "If Docker group was just added, log out and back in first."
