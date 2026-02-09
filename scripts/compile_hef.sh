#!/usr/bin/env bash
# compile_hef.sh — Compile ONNX models to HEF using Hailo DFC
#
# This script supports two modes:
#   1. Native: If hailortcli/DFC is installed locally (x86 machine)
#   2. Docker: Using Hailo's Docker image with QEMU emulation on ARM
#
# Usage:
#   ./scripts/compile_hef.sh <input.onnx> [output_dir] [--hw-arch hailo8l]
#   ./scripts/compile_hef.sh --batch <onnx_dir> [output_dir]
#   ./scripts/compile_hef.sh --batch models/synthetic/onnx models/synthetic/hef
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Default hardware architecture
HW_ARCH="${HW_ARCH:-hailo8l}"

# Docker image for DFC (x86_64, emulated on ARM via QEMU)
DFC_DOCKER_IMAGE="${DFC_DOCKER_IMAGE:-hailo_ai/hailo_sw_suite:2024-10}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }

# ---------------------------------------------------------------------------
# Compilation functions
# ---------------------------------------------------------------------------

compile_single_native() {
    local onnx_path="$1"
    local output_dir="$2"
    local basename
    basename=$(basename "$onnx_path" .onnx)
    local hef_path="$output_dir/${basename}.hef"

    info "Compiling (native): $onnx_path → $hef_path"
    local start_time
    start_time=$(date +%s%N)

    hailo compiler \
        --hw-arch "$HW_ARCH" \
        "$onnx_path" \
        -o "$output_dir" \
        2>&1 | tee "$output_dir/${basename}_compile.log"

    local end_time
    end_time=$(date +%s%N)
    local elapsed_ms=$(( (end_time - start_time) / 1000000 ))

    if [ -f "$hef_path" ]; then
        local size
        size=$(stat -c%s "$hef_path" 2>/dev/null || stat -f%z "$hef_path")
        info "OK: $hef_path ($size bytes, ${elapsed_ms}ms)"
        echo "$basename,$hef_path,$size,$elapsed_ms,ok" >> "$output_dir/compile_results.csv"
    else
        error "FAILED: $onnx_path"
        echo "$basename,,0,$elapsed_ms,failed" >> "$output_dir/compile_results.csv"
    fi
}

compile_single_docker() {
    local onnx_path="$1"
    local output_dir="$2"
    local basename
    basename=$(basename "$onnx_path" .onnx)
    local hef_path="$output_dir/${basename}.hef"

    info "Compiling (Docker/QEMU): $onnx_path → $hef_path"
    local start_time
    start_time=$(date +%s%N)

    # Mount the project dir and run DFC inside container
    docker run --rm --platform linux/amd64 \
        -v "$PROJECT_DIR:/workspace" \
        "$DFC_DOCKER_IMAGE" \
        bash -c "
            cd /workspace && \
            hailo compiler \
                --hw-arch $HW_ARCH \
                '${onnx_path#$PROJECT_DIR/}' \
                -o '${output_dir#$PROJECT_DIR/}' \
                2>&1
        " | tee "$output_dir/${basename}_compile.log"

    local end_time
    end_time=$(date +%s%N)
    local elapsed_ms=$(( (end_time - start_time) / 1000000 ))

    if [ -f "$hef_path" ]; then
        local size
        size=$(stat -c%s "$hef_path" 2>/dev/null || stat -f%z "$hef_path")
        info "OK: $hef_path ($size bytes, ${elapsed_ms}ms)"
        echo "$basename,$hef_path,$size,$elapsed_ms,ok" >> "$output_dir/compile_results.csv"
    else
        error "FAILED: $onnx_path (see $output_dir/${basename}_compile.log)"
        echo "$basename,,0,$elapsed_ms,failed" >> "$output_dir/compile_results.csv"
    fi
}

compile_single() {
    # Auto-detect: use native if hailo compiler exists, otherwise Docker
    if command -v hailo &>/dev/null; then
        compile_single_native "$@"
    elif command -v docker &>/dev/null; then
        compile_single_docker "$@"
    else
        error "Neither 'hailo' CLI nor Docker is available. Cannot compile."
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

usage() {
    echo "Usage:"
    echo "  $0 <input.onnx> [output_dir]"
    echo "  $0 --batch <onnx_dir> [output_dir]"
    echo ""
    echo "Environment variables:"
    echo "  HW_ARCH           Target architecture (default: hailo8l)"
    echo "  DFC_DOCKER_IMAGE  Docker image for DFC (default: hailo_ai/hailo_sw_suite:2024-10)"
    exit 1
}

if [ $# -lt 1 ]; then
    usage
fi

if [ "$1" = "--batch" ]; then
    # Batch mode: compile all ONNX files in a directory
    ONNX_DIR="${2:-$PROJECT_DIR/models/synthetic/onnx}"
    OUTPUT_DIR="${3:-${ONNX_DIR%/onnx}/hef}"

    mkdir -p "$OUTPUT_DIR"
    echo "name,hef_path,size_bytes,compile_time_ms,status" > "$OUTPUT_DIR/compile_results.csv"

    ONNX_FILES=("$ONNX_DIR"/*.onnx)
    TOTAL=${#ONNX_FILES[@]}
    COUNT=0

    info "Batch compiling $TOTAL ONNX files from $ONNX_DIR"
    info "Output: $OUTPUT_DIR"
    info "Target: $HW_ARCH"
    echo

    for onnx_file in "${ONNX_FILES[@]}"; do
        COUNT=$((COUNT + 1))
        echo "--- [$COUNT/$TOTAL] ---"
        compile_single "$onnx_file" "$OUTPUT_DIR" || true
        echo
    done

    info "Batch compilation complete. Results: $OUTPUT_DIR/compile_results.csv"

else
    # Single file mode
    ONNX_FILE="$1"
    OUTPUT_DIR="${2:-$(dirname "$ONNX_FILE")}"

    if [ ! -f "$ONNX_FILE" ]; then
        error "File not found: $ONNX_FILE"
        exit 1
    fi

    mkdir -p "$OUTPUT_DIR"
    compile_single "$ONNX_FILE" "$OUTPUT_DIR"
fi
