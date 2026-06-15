#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== tensorrt-vision-server setup ==="

if [[ ! -d /usr/local/include/crow ]]; then
    echo "Crow not found. Install with:"
    echo "  git clone https://github.com/CrowCpp/Crow.git /tmp/crow"
    echo "  sudo cp -r /tmp/crow/include/* /usr/local/include/"
    echo "Or follow: https://crowcpp.org/master/getting_started/setup/linux/"
fi

if [[ -f "${HOME}/tensorrt-env/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/tensorrt-env/bin/activate"
    echo "Activated virtual environment: ${HOME}/tensorrt-env"
else
    echo "Warning: ${HOME}/tensorrt-env not found. Using current Python environment."
fi

echo "Installing Python dependencies..."
pip uninstall -y tensorrt tensorrt_cu13 tensorrt_cu13_bindings tensorrt_cu13_libs 2>/dev/null || true
pip install -r requirements.txt

echo "Downloading stb_image.h..."
mkdir -p server
if [[ ! -s server/stb_image.h ]]; then
    curl -fsSL "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h" \
        -o server/stb_image.h
else
    echo "stb_image.h already present, skipping download"
fi

echo "Training model and exporting ONNX (this may take a while)..."
python model/export.py

echo "Downloading calibration images..."
mkdir -p model/calibration_data
python - <<'PYEOF'
import urllib.request
from pathlib import Path

calib_dir = Path("model/calibration_data")
# 100 diverse public-domain sample images (256x256 thumbnails).
base_url = "https://picsum.photos/seed/{seed}/256/256.jpg"
for i in range(100):
    dest = calib_dir / f"calib_{i:03d}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        continue
    url = base_url.format(seed=i + 1000)
    print(f"Downloading {dest.name}...")
    urllib.request.urlretrieve(url, dest)
print(f"Calibration images ready in {calib_dir}")
PYEOF

echo "Building INT8 TensorRT engine..."
python model/quantize.py

echo "Building C++ inference server..."
mkdir -p build
cd build
cmake ..
make -j"$(nproc)"
cd ..
chmod +x scripts/run_server.sh

echo ""
echo "Setup complete. Start the server with:"
echo "  ./scripts/run_server.sh"
echo "Or after rebuilding with 'source ~/tensorrt-env/bin/activate && cd build && cmake .. && make':"
echo "  ./build/trt_server"
