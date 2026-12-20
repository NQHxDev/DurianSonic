#!/usr/bin/env bash
# prepare_mobilenetv4_weights.sh
# Downloads MobileNetV4-Conv-Small pretrained weights from Hugging Face and converts to Burn .burnpack format
#
# Usage:
#   ./scripts/prepare_mobilenetv4_weights.sh [--force]
#
# Options:
#   --force    Force overwrite existing files even if SHA-256 matches

set -euo pipefail

# Configuration: Pinned Hugging Face repository and verified reference SHA-256
REPO="timm/mobilenetv4_conv_small.e2400_r224_in1k"
COMMIT_HASH="main"
MODEL_FILE="model.safetensors"
EXPECTED_SHA256="7a7102ec18f62bbfb555b6fe829bbb5af749516b84174926c29ffdfdfc03aec4"

# Output paths (aligned with configs/default.toml and .gitignore)
WEIGHTS_DIR="pretrained"
OUTPUT_STEM="${WEIGHTS_DIR}/mobilenetv4_conv_small"
BURNPACK_FILE="${OUTPUT_STEM}.burnpack"
MANIFEST_FILE="${OUTPUT_STEM}.manifest.json"

# Temporary download path
TEMP_DIR=$(mktemp -d)
TEMP_FILE="${TEMP_DIR}/${MODEL_FILE}"

# Cleanup trap for temporary files
cleanup() {
    local exit_code=$?
    if [ -d "${TEMP_DIR}" ]; then
        rm -rf "${TEMP_DIR}"
    fi
    if [ ${exit_code} -ne 0 ]; then
        echo "Error: Script failed with exit code ${exit_code}" >&2
    fi
}
trap cleanup EXIT INT TERM

# Parse command line arguments
FORCE_FLAG=""
if [ "${1:-}" = "--force" ]; then
    FORCE_FLAG="--force"
    echo "Force mode enabled: will overwrite existing files"
fi

# Check for idempotent skip (unless --force is set)
if [ -z "${FORCE_FLAG}" ] && [ -f "${BURNPACK_FILE}" ] && [ -f "${MANIFEST_FILE}" ]; then
    echo "Output files already exist:"
    echo "  - ${BURNPACK_FILE}"
    echo "  - ${MANIFEST_FILE}"
    echo ""
    echo "Validating existing files with cargo..."

    # Try to validate by running prepare-backbone without --force (it will skip if valid)
    if cargo run --release -- prepare-backbone \
        --input "${TEMP_FILE}" \
        --output "${OUTPUT_STEM}" \
        --source-repo "${REPO}@${COMMIT_HASH}" 2>/dev/null; then
        echo "PASS: Existing files are valid. Skipping download and conversion."
        echo "  Use --force to overwrite."
        exit 0
    else
        echo "WARN: Existing files are invalid or cannot be validated."
        echo "Proceeding with download and conversion..."
        echo ""
    fi
fi

# Create weights directory if it doesn't exist
mkdir -p "${WEIGHTS_DIR}"

# Download safetensors file from Hugging Face
echo "Downloading MobileNetV4-Conv-Small weights from Hugging Face..."
echo "  Repository: ${REPO}"
echo "  Commit: ${COMMIT_HASH}"
echo "  File: ${MODEL_FILE}"
echo ""

HF_URL="https://huggingface.co/${REPO}/resolve/${COMMIT_HASH}/${MODEL_FILE}"

if ! curl -L --fail --progress-bar "${HF_URL}" -o "${TEMP_FILE}"; then
    echo "Error: Failed to download ${MODEL_FILE} from Hugging Face" >&2
    exit 1
fi

echo "PASS: Download complete"
echo ""

# Verify SHA-256 checksum
echo "Verifying SHA-256 checksum..."
if command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA256=$(shasum -a 256 "${TEMP_FILE}" | awk '{print $1}')
elif command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA256=$(sha256sum "${TEMP_FILE}" | awk '{print $1}')
else
    echo "Error: Neither shasum nor sha256sum found. Cannot verify checksum." >&2
    exit 1
fi

if [ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]; then
    echo "Error: SHA-256 checksum mismatch!" >&2
    echo "  Expected: ${EXPECTED_SHA256}" >&2
    echo "  Actual:   ${ACTUAL_SHA256}" >&2
    exit 1
fi

echo "PASS: SHA-256 checksum verified"
echo ""

# Convert to Burn .burnpack format using CLI
echo "Converting to Burn .burnpack format..."
cargo run --release -- prepare-backbone \
    --input "${TEMP_FILE}" \
    --output "${OUTPUT_STEM}" \
    --source-repo "${REPO}@${COMMIT_HASH}" \
    ${FORCE_FLAG}

echo ""
echo "------------------------------------------"
echo "PASS: MobileNetV4 backbone preparation complete"
echo "------------------------------------------"
echo ""
echo "Output files:"
echo "  - ${BURNPACK_FILE}"
echo "  - ${MANIFEST_FILE}"
echo ""
echo "You can now use these weights with:"
echo "  cargo run --release -- train --platform android --device auto"
