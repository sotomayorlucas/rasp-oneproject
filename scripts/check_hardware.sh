#!/usr/bin/env bash
# check_hardware.sh — Diagnóstico completo del Hailo-8L en Raspberry Pi 5
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; }

echo "========================================="
echo " Hailo-8L Hardware Diagnostic"
echo " $(date)"
echo "========================================="
echo

# 1. System info
echo "--- System Info ---"
echo "Board: $(cat /proc/device-tree/model 2>/dev/null || echo 'unknown')"
echo "Kernel: $(uname -r)"
echo "OS: $(cat /etc/os-release | grep PRETTY_NAME | cut -d= -f2 | tr -d '"')"
echo "Arch: $(uname -m)"
echo

# 2. PCIe configuration in config.txt
echo "--- PCIe Config (/boot/firmware/config.txt) ---"
CONFIG="/boot/firmware/config.txt"
if [ ! -f "$CONFIG" ]; then
    CONFIG="/boot/config.txt"
fi

if [ -f "$CONFIG" ]; then
    PCIE_LINES=$(grep -i 'pcie\|hailo' "$CONFIG" 2>/dev/null || true)
    if [ -n "$PCIE_LINES" ]; then
        echo "$PCIE_LINES"
        if echo "$PCIE_LINES" | grep -q "dtparam=pciex1"; then
            ok "PCIe x1 enabled"
        else
            warn "dtparam=pciex1 not found — add it to $CONFIG"
        fi
    else
        fail "No PCIe/Hailo config found in $CONFIG"
        echo "  Add these lines:"
        echo "    dtparam=pciex1"
        echo "    dtparam=pciex1_gen=3"
    fi
else
    fail "Config file not found at /boot/firmware/config.txt or /boot/config.txt"
fi
echo

# 3. PCIe devices
echo "--- PCIe Devices (lspci) ---"
if command -v lspci &>/dev/null; then
    HAILO_PCI=$(lspci -nn 2>/dev/null | grep -i "hailo\|1e60" || true)
    if [ -n "$HAILO_PCI" ]; then
        ok "Hailo device detected on PCIe bus:"
        echo "  $HAILO_PCI"
    else
        fail "Hailo device NOT found on PCIe bus"
        echo "  Full lspci output:"
        lspci -nn 2>/dev/null | sed 's/^/    /'
        echo
        echo "  Possible causes:"
        echo "    1. M.2 module not properly seated"
        echo "    2. PCIe not enabled in config.txt"
        echo "    3. HAT+ not properly connected"
        echo "    4. Need reboot after config change"
    fi
else
    warn "lspci not installed — run: sudo apt install pciutils"
fi
echo

# 4. Device node
echo "--- Device Node ---"
if ls /dev/hailo* 2>/dev/null; then
    ok "Hailo device node exists"
    ls -la /dev/hailo*
else
    fail "No /dev/hailo* device node found"
fi
echo

# 5. Kernel module
echo "--- Kernel Module ---"
if lsmod 2>/dev/null | grep -q hailo; then
    ok "Hailo kernel module loaded:"
    lsmod | grep hailo
else
    # Check if built-in
    if grep -q hailo /proc/modules 2>/dev/null; then
        ok "Hailo module loaded (built-in)"
    elif [ -f "/lib/modules/$(uname -r)/kernel/drivers/media/pci/hailo/hailo_pci.ko"* ]; then
        warn "Hailo module exists but not loaded — try: sudo modprobe hailo_pci"
    else
        fail "Hailo kernel module not found"
    fi
fi
echo

# 6. dmesg
echo "--- Kernel Messages (dmesg) ---"
HAILO_DMESG=$(dmesg 2>/dev/null | grep -i hailo | tail -20 || true)
if [ -n "$HAILO_DMESG" ]; then
    echo "$HAILO_DMESG"
else
    warn "No Hailo messages in dmesg"
fi
echo

# 7. Firmware
echo "--- Firmware ---"
FW_PATHS=(
    "/usr/lib/firmware/hailo/hailo8_fw.bin"
    "/lib/firmware/hailo/hailo8_fw.bin"
    "/usr/lib/firmware/hailo/hailo8l_fw.bin"
)
FW_FOUND=false
for fw in "${FW_PATHS[@]}"; do
    if [ -f "$fw" ]; then
        ok "Firmware found: $fw ($(du -h "$fw" | cut -f1))"
        FW_FOUND=true
    fi
done
if [ "$FW_FOUND" = false ]; then
    fail "No Hailo firmware found"
    echo "  Install with: sudo apt install hailo-firmware"
fi
echo

# 8. HailoRT CLI
echo "--- HailoRT CLI ---"
if command -v hailortcli &>/dev/null; then
    ok "hailortcli found: $(which hailortcli)"
    echo "  Version: $(hailortcli --version 2>/dev/null || echo 'unknown')"
    echo
    echo "  Attempting device identification..."
    hailortcli fw-control identify 2>&1 | sed 's/^/    /' || warn "Could not identify device"
else
    fail "hailortcli not installed"
    echo "  Install with: sudo apt install hailo-all"
fi
echo

# 9. Python hailo packages
echo "--- Python Hailo Packages ---"
for pkg in hailo_platform hailort; do
    if python3 -c "import $pkg" 2>/dev/null; then
        ok "Python package '$pkg' importable"
    else
        warn "Python package '$pkg' not importable"
    fi
done
echo

# 10. Temperature
echo "--- Temperature ---"
if command -v vcgencmd &>/dev/null; then
    echo "  CPU: $(vcgencmd measure_temp)"
else
    if [ -f /sys/class/thermal/thermal_zone0/temp ]; then
        TEMP=$(cat /sys/class/thermal/thermal_zone0/temp)
        echo "  CPU: $((TEMP / 1000)).$((TEMP % 1000 / 100))°C"
    else
        warn "Cannot read temperature"
    fi
fi
echo

echo "========================================="
echo " Diagnostic complete"
echo "========================================="
