#!/usr/bin/env bash
# Download the NL2MP code from GitHub into a directory of your choosing.
#
# Usage:
#   bash scripts/fetch_code.sh [TARGET_DIR]
#
# The default target is ./nl2mp.  The script tries several routes in order and
# stops at the first one that works:
#
#   1. the GitHub tarball (codeload)  -- one file, keeps the layout
#   2. the GitHub zip archive          -- one file, needs unzip
#   3. git clone over SSH             -- needs a key on the GitHub account
#   4. git clone over HTTPS           -- needs a token if the repo is private
#
# After the download it prints a short self check so that you can see at once
# whether the code arrived intact.

set -u

REPO="Lazarus1207/RL"
BRANCH="main"

TARGET="${1:-$HOME/nl2mp}"

echo "========================================================================"
echo " target:  ${TARGET}"
echo " repo:    ${REPO} (branch ${BRANCH})"
echo "========================================================================"
echo

# --------------------------------------------------------------------------
# 0. is there room, and is there a tool to download with?
# --------------------------------------------------------------------------
have_wget=0
have_curl=0
command -v wget >/dev/null 2>&1 && have_wget=1
command -v curl >/dev/null 2>&1 && have_curl=1

if [ "$have_wget" -eq 0 ] && [ "$have_curl" -eq 0 ]; then
  echo "Neither wget nor curl is available.  Try:"
  echo "  conda install -y wget        # or"
  echo "  apt-get install -y wget curl  # or"
  echo "  yum install -y wget curl"
  echo
  echo "Alternatively, download the tarball on your own machine and copy it"
  echo "over with:  scp <file> <server>:~/"
  exit 1
fi

fetch() {
  # fetch <url> <output>
  if [ "$have_wget" -eq 1 ]; then
    wget -q --show-progress --tries=3 --timeout=30 -O "$2" "$1"
  else
    curl -fL --retry 3 --connect-timeout 30 -o "$2" "$1"
  fi
}

# --------------------------------------------------------------------------
# 1. the tarball (the preferred route: one file, the layout is preserved)
# --------------------------------------------------------------------------
TARBALL_URL="https://codeload.github.com/${REPO}/tar.gz/refs/heads/${BRANCH}"
TARBALL_FILE="${TMPDIR:-/tmp}/nl2mp-${BRANCH}.tar.gz"

echo "--- 1/4  the tarball"
if fetch "${TARBALL_URL}" "${TARBALL_FILE}"; then
  echo "    downloaded: $(du -h "${TARBALL_FILE}" | cut -f1)"
  mkdir -p "${TARGET}"
  tar xzf "${TARBALL_FILE}" -C "${TARGET}" --strip-components=1
  rm -f "${TARBALL_FILE}"
  echo "    extracted into ${TARGET}"
  METHOD="tarball"
else
  echo "    failed"
  METHOD=""
fi

# --------------------------------------------------------------------------
# 2. the zip archive
# --------------------------------------------------------------------------
if [ -z "${METHOD}" ]; then
  echo "--- 2/4  the zip archive"
  ZIP_URL="https://codeload.github.com/${REPO}/zip/refs/heads/${BRANCH}"
  ZIP_FILE="${TMPDIR:-/tmp}/nl2mp-${BRANCH}.zip"
  if fetch "${ZIP_URL}" "${ZIP_FILE}"; then
    if command -v unzip >/dev/null 2>&1; then
      mkdir -p "${TARGET}"
      unzip -q "${ZIP_FILE}" -d "${TARGET}"
      # the archive has a single top-level directory (RL-main); flatten it
      INNER="$(find "${TARGET}" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
      if [ -n "${INNER}" ]; then
        shopt -s dotglob
        mv "${INNER}"/* "${TARGET}/" 2>/dev/null || true
        rmdir "${INNER}" 2>/dev/null || true
        shopt -u dotglob
      fi
      rm -f "${ZIP_FILE}"
      echo "    extracted into ${TARGET}"
      METHOD="zip"
    else
      echo "    downloaded, but unzip is not installed.  Install it with:"
      echo "      conda install -y unzip    # or   apt-get install -y unzip"
      echo "    then run this script again."
      rm -f "${ZIP_FILE}"
    fi
  else
    echo "    failed"
  fi
fi

# --------------------------------------------------------------------------
# 3. git over SSH
# --------------------------------------------------------------------------
if [ -z "${METHOD}" ]; then
  echo "--- 3/4  git clone over SSH"
  if command -v git >/dev/null 2>&1; then
    if git clone --depth 1 -b "${BRANCH}" "git@github.com:${REPO}.git" "${TARGET}" 2>/dev/null; then
      echo "    cloned into ${TARGET}"
      METHOD="ssh"
    else
      echo "    failed (is your public key registered on the GitHub account?)"
      rm -rf "${TARGET}"
    fi
  else
    echo "    git is not installed"
  fi
fi

# --------------------------------------------------------------------------
# 4. git over HTTPS
# --------------------------------------------------------------------------
if [ -z "${METHOD}" ]; then
  echo "--- 4/4  git clone over HTTPS"
  if command -v git >/dev/null 2>&1; then
    if git clone --depth 1 -b "${BRANCH}" "https://github.com/${REPO}.git" "${TARGET}" 2>/dev/null; then
      echo "    cloned into ${TARGET}"
      METHOD="https"
    else
      echo "    failed"
      rm -rf "${TARGET}"
    fi
  else
    echo "    git is not installed"
  fi
fi

if [ -z "${METHOD}" ]; then
  echo
  echo "========================================================================"
  echo " Every route failed."
  echo "========================================================================"
  echo "The most reliable fallback: download the archive on your own machine"
  echo "and copy it over."
  echo
  echo "  on Windows:   scp LLM-upload.tar.gz <server>:~/"
  echo "  on the server: tar xzf ~/LLM-upload.tar.gz -C ~/ --strip-components=1"
  echo
  exit 1
fi

echo
echo "========================================================================"
echo " downloaded by: ${METHOD}"
echo "========================================================================"

# --------------------------------------------------------------------------
# the self check
# --------------------------------------------------------------------------
cd "${TARGET}" || exit 1

echo
echo "--- the self check"

missing=0
for f in pyproject.toml README.md \
         src/nl2mp/ir/model.py \
         src/nl2mp/verify/lp/__init__.py \
         src/nl2mp/verify/ode/__init__.py \
         src/nl2mp/verify/pde/__init__.py \
         src/nl2mp/training/loop.py \
         scripts/train_sft.py \
         scripts/train_grpo.py \
         scripts/run_all.sh \
         scripts/build_data.py \
         scripts/check_gpu_path.py ; do
  if [ -f "${f}" ]; then
    printf '  ok      %s\n' "${f}"
  else
    printf '  MISSING %s\n' "${f}"
    missing=$((missing + 1))
  fi
done

PYCOUNT="$(find . -name '*.py' -not -path './.git/*' | wc -l)"
echo "  the python files: ${PYCOUNT}"

echo
if [ "${missing}" -eq 0 ]; then
  echo "The code arrived intact.  Next:"
  echo
  echo "  cd ${TARGET}"
  echo "  source /DATA/disk2/zhongyingze/venvs/nl2mp/bin/activate"
  echo "  python -m pip install -e . --no-build-isolation -q"
  echo
  echo "  # the versions have to fit together: transformers 5.x needs torch"
  echo "  # >= 2.6 and disables its torch backend when it finds an older one."
  echo "  python -m pip install 'transformers>=4.56,<5'"
  echo "  python -m pip install 'torch<2.6' --index-url https://download.pytorch.org/whl/cu121"
  echo
  echo "  python -m scripts.build_data --output data/dataset --instances 200 --seed 13"
  echo "  python -m pytest tests -q            # expect 174 passed"
else
  echo "WARNING: ${missing} file(s) are missing.  Do not start the training."
fi

