#!/bin/sh
set -eu

BASE_URL="${HERMIFERRO_BASE_URL:-__BASE_URL__}"
VERSION="__VERSION__"
PREFIX="${HERMIFERRO_INSTALL_DIR:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"

need_cmd() {
    command -v "$1" >/dev/null 2>&1
}

download() {
    url="$1"
    dest="$2"
    if need_cmd curl; then
        curl -fsSL "$url" -o "$dest"
    elif need_cmd wget; then
        wget -qO "$dest" "$url"
    else
        echo "error: curl or wget is required to download hermiferro" >&2
        exit 1
    fi
}

sha256_file() {
    if need_cmd sha256sum; then
        sha256sum "$1" | awk '{print $1}'
    elif need_cmd shasum; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "error: sha256sum or shasum is required to verify the download" >&2
        exit 1
    fi
}

os="$(uname -s)"
arch="$(uname -m)"

case "$os" in
    Darwin)
        lib_ext="dylib"
        case "$arch" in
            arm64|aarch64) target="aarch64-apple-darwin" ;;
            x86_64)        target="x86_64-apple-darwin" ;;
            *)
                echo "error: unsupported macOS architecture '$arch'. Build from source with cargo instead." >&2
                exit 1
                ;;
        esac
        ;;
    Linux)
        lib_ext="so"
        case "$arch" in
            x86_64|amd64) target="x86_64-unknown-linux-gnu" ;;
            *)
                echo "error: no prebuilt Linux binary for '$arch' yet. Install Rust 1.98+ and build from source with cargo." >&2
                exit 1
                ;;
        esac
        ;;
    *)
        echo "error: unsupported OS '$os'. On Windows, use install.ps1 in PowerShell." >&2
        exit 1
        ;;
esac

archive="hermiferro-v${VERSION}-${target}.tar.gz"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "Downloading ${archive}..."
download "${BASE_URL}/releases/${archive}" "${tmp}/${archive}"
download "${BASE_URL}/releases/SHA256SUMS.txt" "${tmp}/SHA256SUMS.txt"

expected="$(awk -v f="$archive" '$2 == f || $2 == ("*" f) { print $1; exit }' "${tmp}/SHA256SUMS.txt")"
if [ -z "$expected" ]; then
    echo "error: ${archive} not listed in SHA256SUMS.txt" >&2
    exit 1
fi
actual="$(sha256_file "${tmp}/${archive}")"
if [ "$actual" != "$expected" ]; then
    echo "error: SHA-256 mismatch for ${archive}" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    exit 1
fi

tar -xzf "${tmp}/${archive}" -C "$tmp"
pkg_dir="${tmp}/hermiferro-v${VERSION}-${target}"
lib_name="libhermiferro.${lib_ext}"
if [ ! -f "${pkg_dir}/hermiferro" ] || [ ! -f "${pkg_dir}/${lib_name}" ]; then
    echo "error: unexpected archive layout in ${archive}" >&2
    exit 1
fi

mkdir -p "$BIN_DIR" "$LIB_DIR"
cp "${pkg_dir}/hermiferro" "${BIN_DIR}/hermiferro.tmp.$$"
chmod 755 "${BIN_DIR}/hermiferro.tmp.$$"
mv -f "${BIN_DIR}/hermiferro.tmp.$$" "${BIN_DIR}/hermiferro"

cp "${pkg_dir}/${lib_name}" "${LIB_DIR}/${lib_name}.tmp.$$"
chmod 755 "${LIB_DIR}/${lib_name}.tmp.$$"
mv -f "${LIB_DIR}/${lib_name}.tmp.$$" "${LIB_DIR}/${lib_name}"

echo "Installed CLI to ${BIN_DIR}/hermiferro"
echo "Installed C ABI shared library to ${LIB_DIR}/${lib_name}"

"${BIN_DIR}/hermiferro" --version

case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        echo ""
        echo "Add ${BIN_DIR} to your PATH to run hermiferro directly:"
        case "${SHELL:-}" in
            */zsh)  echo "  echo 'export PATH=\"${BIN_DIR}:\$PATH\"' >> ~/.zshrc && . ~/.zshrc" ;;
            */bash) echo "  echo 'export PATH=\"${BIN_DIR}:\$PATH\"' >> ~/.bashrc && . ~/.bashrc" ;;
            *)      echo "  export PATH=\"${BIN_DIR}:\$PATH\"" ;;
        esac
        ;;
esac
echo ""
echo "To point Julia/NCTSSoS.Hermiferro or C/Swift callers at the installed shared library:"
echo "  export HERMIFERRO_LIBRARY=\"${LIB_DIR}/${lib_name}\""
