#!/usr/bin/env bash
set -euo pipefail

# Build libpyrowave-shared from pinned upstream commits (Themaister/pyrowave + Granite).
#
# RustDesk runtime discovery order for libpyrowave-shared (libs/scrap/src/common/pyrowave_dl.rs):
#   1. RUSTDESK_PYROWAVE_LIB=/path/to/libpyrowave-shared.so.1
#   2. Alongside the RustDesk executable (<exe_dir>/libpyrowave-shared.so.1 or .so)
#   3. System dynamic linker paths (LD_LIBRARY_PATH, /usr/local/lib, /usr/lib, ...)

PYROWAVE_REPO="${PYROWAVE_REPO:-https://github.com/Themaister/pyrowave.git}"
PYROWAVE_COMMIT="${PYROWAVE_COMMIT:-a32b05e03d70826b19d4d11ff74fe166ed74371b}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SRC_DIR="${PYROWAVE_SRC_DIR:-${REPO_ROOT}/third_party/pyrowave}"
BUILD_DIR="${PYROWAVE_BUILD_DIR:-}"
INSTALL_DIR="${PYROWAVE_INSTALL_DIR:-}"
RUN_VALIDATE=0
DO_UPDATE=0
DO_CLEAN=0
ALLOW_UNPINNED=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Build libpyrowave-shared (Release, CMake + Ninja) from pinned upstream commits:
  Themaister/pyrowave: ${PYROWAVE_COMMIT}
  Granite:             pinned by pyrowave/checkout_granite.sh

Options:
  --src <dir>          PyroWave source directory (env: PYROWAVE_SRC_DIR)
                       Default: ${REPO_ROOT}/third_party/pyrowave
  --build <dir>        CMake build directory (env: PYROWAVE_BUILD_DIR)
                       Default: <src>/build
  --install-dir <dir>  Copy libpyrowave-shared.so* into <dir> (env: PYROWAVE_INSTALL_DIR)
  --validate           Also build and run pyrowave-device-validation
  --update             Fetch and checkout the pinned pyrowave and Granite commits
  --clean              Remove <build> before configuring
  --allow-unpinned     Allow building an existing --src checkout at a different commit
  -h, --help           Show this help message

Required tools:
  cmake, ninja, git, c++

RustDesk shared-library discovery order:
  1. RUSTDESK_PYROWAVE_LIB=/path/to/libpyrowave-shared.so.1
  2. Next to the RustDesk executable (<exe_dir>/libpyrowave-shared.so.1 or .so)
  3. System linker search path (LD_LIBRARY_PATH, /usr/local/lib, /usr/lib)
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing required tool: $1"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)
      [[ $# -ge 2 ]] || die "--src requires a directory argument"
      SRC_DIR="$2"
      shift 2
      ;;
    --build)
      [[ $# -ge 2 ]] || die "--build requires a directory argument"
      BUILD_DIR="$2"
      shift 2
      ;;
    --install-dir)
      [[ $# -ge 2 ]] || die "--install-dir requires a directory argument"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --validate)
      RUN_VALIDATE=1
      shift
      ;;
    --update)
      DO_UPDATE=1
      shift
      ;;
    --clean)
      DO_CLEAN=1
      shift
      ;;
    --allow-unpinned)
      ALLOW_UNPINNED=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (try --help)"
      ;;
  esac
done

for tool in cmake ninja git c++; do
  require_cmd "$tool"
done

if [[ -z "${BUILD_DIR}" ]]; then
  BUILD_DIR="${SRC_DIR}/build"
fi

if [[ ! -d "${SRC_DIR}" || ! -f "${SRC_DIR}/CMakeLists.txt" ]]; then
  echo "==> Cloning PyroWave into ${SRC_DIR}"
  mkdir -p "${SRC_DIR}"
  git -C "${SRC_DIR}" init -q
  git -C "${SRC_DIR}" remote add origin "${PYROWAVE_REPO}"
  git -C "${SRC_DIR}" fetch --depth 1 origin "${PYROWAVE_COMMIT}"
  git -C "${SRC_DIR}" checkout -q FETCH_HEAD
elif [[ -d "${SRC_DIR}/.git" ]]; then
  CURRENT_HEAD="$(git -C "${SRC_DIR}" rev-parse HEAD)"
  if [[ "${DO_UPDATE}" -eq 1 ]]; then
    echo "==> Updating PyroWave checkout to ${PYROWAVE_COMMIT}"
    git -C "${SRC_DIR}" fetch --depth 1 origin "${PYROWAVE_COMMIT}"
    git -C "${SRC_DIR}" checkout -q FETCH_HEAD
  elif [[ "${CURRENT_HEAD}" != "${PYROWAVE_COMMIT}" && "${ALLOW_UNPINNED}" -ne 1 ]]; then
    die "source checkout ${SRC_DIR} is at ${CURRENT_HEAD}, expected ${PYROWAVE_COMMIT} (pass --update or --allow-unpinned)"
  fi
fi

if [[ "${DO_UPDATE}" -eq 1 || ! -f "${SRC_DIR}/Granite/CMakeLists.txt" ]]; then
  echo "==> Checking out Granite dependency via checkout_granite.sh"
  (
    cd "${SRC_DIR}"
    bash ./checkout_granite.sh
  )
fi

GRANITE_PATCH="${SCRIPT_DIR}/patches/granite-cachedhost-readback.patch"
if [[ -f "${GRANITE_PATCH}" && -d "${SRC_DIR}/Granite/.git" ]]; then
  if git -C "${SRC_DIR}/Granite" apply --check "${GRANITE_PATCH}" 2>/dev/null; then
    echo "==> Applying Granite CachedHost readback patch"
    git -C "${SRC_DIR}/Granite" apply "${GRANITE_PATCH}"
  fi
fi

if [[ "${DO_CLEAN}" -eq 1 && -d "${BUILD_DIR}" ]]; then
  echo "==> Cleaning build directory ${BUILD_DIR}"
  rm -rf "${BUILD_DIR}"
fi

if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
  echo "==> Configuring CMake (Release, Ninja) in ${BUILD_DIR}"
  cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release
fi

TARGETS=("pyrowave-shared")
if [[ "${RUN_VALIDATE}" -eq 1 ]]; then
  TARGETS+=("pyrowave-device-validation")
fi

echo "==> Building target(s): ${TARGETS[*]}"
cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}"

SHLIB_REAL="$(find "${BUILD_DIR}" -maxdepth 1 -type f -name 'libpyrowave-shared.so.*' | sort | head -n 1 || true)"
[[ -n "${SHLIB_REAL}" ]] || die "expected libpyrowave-shared.so.* in ${BUILD_DIR}, none found"

if [[ -n "${INSTALL_DIR}" ]]; then
  echo "==> Installing libpyrowave-shared.so* to ${INSTALL_DIR}"
  mkdir -p "${INSTALL_DIR}"
  cp -a "${BUILD_DIR}"/libpyrowave-shared.so* "${INSTALL_DIR}/"
fi

if [[ "${RUN_VALIDATE}" -eq 1 ]]; then
  echo "==> Running pyrowave-device-validation"
  "${BUILD_DIR}/pyrowave-device-validation"
fi

echo ""
echo "Built: ${SHLIB_REAL}"
if [[ -n "${INSTALL_DIR}" ]]; then
  echo "Installed into: ${INSTALL_DIR}"
fi
echo ""
echo "RustDesk discovers libpyrowave-shared in this order:"
echo "  1. RUSTDESK_PYROWAVE_LIB=\"${BUILD_DIR}/libpyrowave-shared.so.1\""
echo "  2. Copy libpyrowave-shared.so* alongside the rustdesk binary (e.g. target/release/)"
echo "  3. Place in a system linker path (LD_LIBRARY_PATH or /usr/local/lib + ldconfig)"
