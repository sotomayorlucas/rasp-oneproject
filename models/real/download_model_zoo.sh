#!/usr/bin/env bash
# download_model_zoo.sh — Download pre-compiled HEF models from Hailo Model Zoo
#
# The Hailo Model Zoo provides pre-compiled HEF files for common architectures.
# These are already optimized and quantized for Hailo-8/8L.
#
# Source: https://github.com/hailo-ai/hailo_model_zoo
#
# Usage:
#   ./models/real/download_model_zoo.sh [--output-dir models/real/hef]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
OUTPUT_DIR="${1:-$SCRIPT_DIR/hef}"
ONNX_DIR="$SCRIPT_DIR/onnx"

mkdir -p "$OUTPUT_DIR" "$ONNX_DIR"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; }

echo "========================================="
echo " Hailo Model Zoo — Download HEFs"
echo "========================================="
echo "Output: $OUTPUT_DIR"
echo

# ---------------------------------------------------------------------------
# Method 1: Clone Hailo Model Zoo and use its download scripts
# ---------------------------------------------------------------------------

MODEL_ZOO_DIR="$PROJECT_DIR/.hailo_model_zoo"

if [ ! -d "$MODEL_ZOO_DIR" ]; then
    info "Cloning Hailo Model Zoo..."
    git clone --depth 1 https://github.com/hailo-ai/hailo_model_zoo.git "$MODEL_ZOO_DIR" || {
        warn "Could not clone Model Zoo. Trying direct downloads..."
    }
fi

# ---------------------------------------------------------------------------
# Model definitions — names as they appear in the Model Zoo
# ---------------------------------------------------------------------------

# Models we want to benchmark (Hailo Model Zoo names)
declare -A MODELS=(
    ["mobilenet_v2"]="classification"
    ["efficientnet_lite0"]="classification"
    ["resnet_v1_50"]="classification"
    ["yolov8n"]="object_detection"
    ["yolov8s"]="object_detection"
    ["ssd_mobilenet_v1"]="object_detection"
)

# ---------------------------------------------------------------------------
# Method 2: Use hailo CLI to download (if available)
# ---------------------------------------------------------------------------

download_with_hailo_cli() {
    local model_name="$1"

    if command -v hailo &>/dev/null; then
        info "Downloading $model_name via hailo CLI..."
        hailo model-zoo download "$model_name" --hw-arch hailo8l -o "$OUTPUT_DIR/" 2>&1 || {
            warn "hailo CLI download failed for $model_name"
            return 1
        }
        return 0
    fi
    return 1
}

# ---------------------------------------------------------------------------
# Method 3: Direct download from Hailo's public HEF URLs
# ---------------------------------------------------------------------------

# Known public HEF download URLs (these may change — check hailo.ai/developer-zone)
declare -A HEF_URLS=(
    # These URLs are placeholders — replace with actual URLs from Hailo's website
    # or use the hailo model-zoo CLI
)

download_direct() {
    local model_name="$1"
    local url="${HEF_URLS[$model_name]:-}"

    if [ -n "$url" ]; then
        info "Downloading $model_name from direct URL..."
        wget -q --show-progress -O "$OUTPUT_DIR/${model_name}.hef" "$url" || {
            warn "Direct download failed for $model_name"
            return 1
        }
        return 0
    fi
    return 1
}

# ---------------------------------------------------------------------------
# Method 4: Use the Model Zoo Python API
# ---------------------------------------------------------------------------

download_with_python() {
    local model_name="$1"

    python3 -c "
import sys
sys.path.insert(0, '$MODEL_ZOO_DIR')
try:
    from hailo_model_zoo.core.main_utils import get_network_info
    info = get_network_info('$model_name')
    print(f'Model info: {info}')
except Exception as e:
    print(f'Python API failed: {e}')
    sys.exit(1)
" 2>&1 || return 1
}

# ---------------------------------------------------------------------------
# Main download loop
# ---------------------------------------------------------------------------

DOWNLOADED=0
FAILED=0

for model_name in "${!MODELS[@]}"; do
    category="${MODELS[$model_name]}"
    hef_file="$OUTPUT_DIR/${model_name}.hef"

    echo "--- $model_name ($category) ---"

    if [ -f "$hef_file" ]; then
        info "Already exists: $hef_file ($(du -h "$hef_file" | cut -f1))"
        DOWNLOADED=$((DOWNLOADED + 1))
        echo
        continue
    fi

    # Try methods in order
    if download_with_hailo_cli "$model_name"; then
        DOWNLOADED=$((DOWNLOADED + 1))
    elif download_direct "$model_name"; then
        DOWNLOADED=$((DOWNLOADED + 1))
    else
        warn "Could not download $model_name automatically."
        echo "  Manual download:"
        echo "    1. Visit https://hailo.ai/developer-zone/model-zoo/"
        echo "    2. Search for '$model_name'"
        echo "    3. Download the HEF for Hailo-8L"
        echo "    4. Place it at: $hef_file"
        FAILED=$((FAILED + 1))
    fi
    echo
done

# ---------------------------------------------------------------------------
# Also download ONNX versions for CPU baseline comparison
# ---------------------------------------------------------------------------

echo "========================================="
echo " Downloading ONNX models for CPU baseline"
echo "========================================="
echo

declare -A ONNX_URLS=(
    ["mobilenet_v2"]="https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
    ["resnet_v1_50"]="https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet50-v1-12.onnx"
)

for model_name in "${!ONNX_URLS[@]}"; do
    url="${ONNX_URLS[$model_name]}"
    onnx_file="$ONNX_DIR/${model_name}.onnx"

    if [ -f "$onnx_file" ]; then
        info "Already exists: $onnx_file"
        continue
    fi

    info "Downloading ONNX: $model_name"
    wget -q --show-progress -O "$onnx_file" "$url" 2>&1 || {
        warn "ONNX download failed for $model_name"
    }
done

echo
echo "========================================="
echo " Summary"
echo "========================================="
echo "  Downloaded: $DOWNLOADED"
echo "  Failed:     $FAILED"
echo "  HEF dir:    $OUTPUT_DIR"
echo "  ONNX dir:   $ONNX_DIR"
echo

# List downloaded files
echo "Files:"
ls -lh "$OUTPUT_DIR"/*.hef 2>/dev/null || echo "  (no HEF files)"
ls -lh "$ONNX_DIR"/*.onnx 2>/dev/null || echo "  (no ONNX files)"
