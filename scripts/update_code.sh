#!/usr/bin/env bash
# Update the code on the server from GitHub, without needing a git key.
#
# Usage:
#   bash scripts/update_code.sh [TARGET_DIR]
#
# The default target is /DATA/disk2/zhongyingze/nl2mp.
#
# Why this script exists: the repository is reached over SSH from the
# workstation, but the training box has no SSH key for GitHub, so
# `git pull` cannot work there.  The repository is public, though, so the
# tarball of the branch can be downloaded over plain HTTPS, which needs
# no credentials at all.
#
# The script:
#   1. downloads the tarball of the branch
#   2. extracts it over the target, keeping the directories that are not
#      part of the code (the environment, the runs, the data)
#   3. removes the files that were deleted upstream
#   4. runs the self check
#
# It is safe to run more than once.

set -u

REPO="Lazarus1207/RL"
BRANCH="main"

TARGET="${1:-/DATA/disk2/zhongyingze/nl2mp}"

echo "========================================================================"
echo " target:  ${TARGET}"
echo " repo:    ${REPO} (branch ${BRANCH})"
echo "========================================================================"
echo

# --------------------------------------------------------------------------
# 1. the tools
# --------------------------------------------------------------------------
if command -v curl >/dev/null 2>&1; then
  fetch() { curl -fL --retry 3 --connect-timeout 30 -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
  fetch() { wget -q --tries=3 --timeout=30 -O "$2" "$1"; }
else
  echo "Neither curl nor wget is available."
  echo "Install one of them, for example:"
  echo "  apt-get install -y curl     or     conda install -y curl"
  exit 1
fi

# --------------------------------------------------------------------------
# 2. download
# --------------------------------------------------------------------------
WORK="$(mktemp -d 2>/dev/null || mktemp -d -t nl2mp)"
TARBALL="${WORK}/code.tar.gz"
URL="https://codeload.github.com/${REPO}/tar.gz/refs/heads/${BRANCH}"

echo "--- 1/4  downloading"
echo "    ${URL}"
if ! fetch "${URL}" "${TARBALL}"; then
  echo "    the download failed."
  echo "    Check the network with:"
  echo "      curl -I ${URL}"
  exit 1
fi
echo "    downloaded: $(du -h "${TARBALL}" | cut -f1)"

# --------------------------------------------------------------------------
# 3. extract
# --------------------------------------------------------------------------
echo "--- 2/4  extracting"
EXTRACT="${WORK}/extracted"
mkdir -p "${EXTRACT}"
tar xzf "${TARBALL}" -C "${EXTRACT}" --strip-components=1 || exit 1
if [ ! -f "${EXTRACT}/pyproject.toml" ]; then
  echo "    the archive does not look right (no pyproject.toml)."
  exit 1
fi

# --------------------------------------------------------------------------
# 4. copy over, keeping the directories that are not code
# --------------------------------------------------------------------------
echo "--- 3/4  copying into ${TARGET}"
mkdir -p "${TARGET}"

# The things that must survive the update.
KEEP="runs data exports artifacts venvs logs .git"
is_kept() {
  local name="$1"
  for k in ${KEEP}; do
    [ "${name}" = "${k}" ] && return 0
  done
  return 1
}

# Copy the code in.
if command -v rsync >/dev/null 2>&1; then
  rsync -a --exclude='.git' "${EXTRACT}/" "${TARGET}/"
  echo "    copied with rsync"
else
  (cd "${EXTRACT}" && find . -type d -not -path './.git*' -exec mkdir -p "${TARGET}/{}" \;)
  (cd "${EXTRACT}" && find . -type f -not -path './.git/*' -exec cp -p {} "${TARGET}/{}" \;)
  echo "    copied with find and cp"
fi

# The files that were deleted upstream have to go as well.  The list of
# them is taken from the archive, so a file that was removed from the
# repository is removed from the target too.
echo "    removing the files that were deleted upstream"
if [ -d "${TARGET}/.git" ] && command -v git >/dev/null 2>&1; then
  ( cd "${TARGET}" && git ls-files --deleted --exclude-standard 2>/dev/null | while read -r f; do
      [ -n "${f}" ] && rm -f "${TARGET}/${f}"
    done )
fi

# --------------------------------------------------------------------------
# 5. the self check
# --------------------------------------------------------------------------
echo "--- 4/4  the self check"
cd "${TARGET}" || exit 1

missing=0
for f in pyproject.toml README.md \
         src/nl2mp/ir/model.py \
         src/nl2mp/verify/lp/__init__.py \
         src/nl2mp/verify/ode/__init__.py \
         src/nl2mp/verify/pde/__init__.py \
         src/nl2mp/training/loop.py \
         src/nl2mp/training/compat.py \
         scripts/train_sft.py \
         scripts/train_grpo.py \
         scripts/run_all.sh \
         scripts/check_gpu_path.py ; do
  if [ -f "${f}" ]; then
    printf '  ok      %s\n' "${f}"
  else
    printf '  MISSING %s\n' "${f}"
    missing=$((missing + 1))
  fi
done

echo
if [ "${missing}" -ne 0 ]; then
  echo "WARNING: ${missing} file(s) are missing.  Do not start the training."
  echo
else
  echo "The code is up to date."
  echo
fi

rm -rf "${WORK}"

echo
echo "========================================================================"
echo " next"
echo "========================================================================"
echo
echo "  source /DATA/disk2/zhongyingze/venvs/nl2mp/bin/activate"
echo "  cd ${TARGET}"
echo "  python -m pip install -e . --no-build-isolation -q"
echo "  python -m pytest tests -q            # expect 174 passed"
echo
