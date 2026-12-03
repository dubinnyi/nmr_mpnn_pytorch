#!/usr/bin/env bash
# Download NMRShiftDB2 2D and 3D SDF archives from SourceForge into the target directory.
# Usage:
#   bash data/download_nmrshiftdb2.sh [all|2d|3d] [target_dir]
# Idempotent: skips any file that already exists and meets the minimum byte size.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-all}"
TARGET_DIR="${2:-$SCRIPT_DIR}"
mkdir -p "$TARGET_DIR"

URL_2D="https://sourceforge.net/projects/nmrshiftdb2/files/data/nmrshiftdb2withsignals.sd/download"
URL_3D="https://sourceforge.net/projects/nmrshiftdb2/files/data/nmrshiftdb2withsignals_3d.sd/download"

MIN_BYTES_2D=140000000  # ~151.2 MB full 2D SDF
MIN_BYTES_3D=75000000   # ~89.6 MB full 3D SDF

file_size_bytes() {
    local f="$1"
    if [[ ! -f "$f" ]]; then
        echo 0
        return
    fi
    stat -c%s "$f" 2>/dev/null || wc -c < "$f"
}

download_one() {
    local filename="$1"
    local url="$2"
    local min_bytes="$3"
    local dst="${TARGET_DIR}/${filename}"
    local tmp="${dst}.part"

    local cur_size
    cur_size="$(file_size_bytes "$dst")"
    if (( cur_size >= min_bytes )); then
        echo "[download_nmrshiftdb2] Already present (${cur_size} bytes): ${dst}"
        return 0
    fi

    echo "[download_nmrshiftdb2] Downloading ${dst} from ${url} ..."
    if command -v wget >/dev/null 2>&1; then
        wget -c --tries=5 -O "$tmp" "$url"
    elif command -v curl >/dev/null 2>&1; then
        curl -fL -C - --retry 5 -o "$tmp" "$url"
    else
        echo "[download_nmrshiftdb2] ERROR: Neither wget nor curl is installed." >&2
        return 1
    fi

    local dl_size
    dl_size="$(file_size_bytes "$tmp")"
    if (( dl_size < min_bytes )); then
        echo "[download_nmrshiftdb2] ERROR: Downloaded file looks truncated (${dl_size} < ${min_bytes} bytes): ${tmp}" >&2
        return 1
    fi

    mv -f "$tmp" "$dst"
    echo "[download_nmrshiftdb2] -> Saved ${dst} (${dl_size} bytes)"
}

case "$MODE" in
    all)
        download_one "nmrshiftdb2withsignals_3d.sd" "$URL_3D" "$MIN_BYTES_3D"
        download_one "nmrshiftdb2withsignals.sd" "$URL_2D" "$MIN_BYTES_2D"
        ;;
    3d)
        download_one "nmrshiftdb2withsignals_3d.sd" "$URL_3D" "$MIN_BYTES_3D"
        ;;
    2d)
        download_one "nmrshiftdb2withsignals.sd" "$URL_2D" "$MIN_BYTES_2D"
        ;;
    *)
        echo "Usage: $0 [all|2d|3d] [target_dir]" >&2
        exit 2
        ;;
esac
