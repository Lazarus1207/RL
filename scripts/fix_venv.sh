#!/usr/bin/env bash
# Install the environment without needing python3-venv, conda, or any
# assumption about where the disk space is.
#
# Usage:  bash scripts/fix_venv.sh
#
# Why this script exists: on this server `python3 -m venv` fails with
#   "ensurepip is not available"
# because the Debian package python3.10-venv is not installed, and the home
# directory is too small to hold the pip cache.
#
# This script:
#   1. finds the disk with the most room
#   2. installs virtualenv with pip --user (pip is already there)
#   3. creates the environment with virtualenv
#   4. installs torch and the training stack
#   5. installs the project and runs the tests
#
# It is safe to run more than once.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"

hr() { printf '%s\n' "----------------------------------------------------------------------"; }

# ---------------------------------------------------------------------------
# 1. the disk
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 1. the disks"
echo "========================================================================"
hr
BEST=""
BEST_FREE=0
for cand in /DATA/disk1 /DATA/disk2 /DATA /scratch /data /mnt "${HOME}"; do
  [ -d "${cand}" ] || continue
  [ -w "${cand}" ] || continue
  kb="$(df -Pk "${cand}" 2>/dev/null | awk 'NR==2 {print $4}')"
  [ -n "${kb}" ] || continue
  printf "    %-14s %7d GB free\n" "${cand}" "$((kb / 1024 / 1024))"
  if [ "${kb}" -gt "${BEST_FREE}" ]; then
    BEST_FREE="${kb}"
    BEST="${cand}"
  fi
done
[ -n "${BEST}" ] || { echo "no writable disk"; exit 1; }
echo
echo "    chosen: ${BEST}  ($((BEST_FREE / 1024 / 1024)) GB free)"
echo

ENV_ROOT="${BEST}/$(basename "${HOME}")/nl2mp_env"
mkdir -p "${ENV_ROOT}" || exit 1
export PIP_CACHE_DIR="${ENV_ROOT}/pip_cache"
export TMPDIR="${ENV_ROOT}/tmp"
mkdir -p "${PIP_CACHE_DIR}" "${TMPDIR}"

# ---------------------------------------------------------------------------
# 2. free the home directory
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 2. freeing the home directory"
echo "========================================================================"
hr
for c in "${HOME}/.cache/pip" "${HOME}/.cache/uv"; do
  if [ -d "${c}" ]; then
    sz="$(du -sh "${c}" 2>/dev/null | cut -f1)"
    rm -rf "${c}" 2>/dev/null
    echo "    removed ${c} (${sz})"
  fi
done
df -h "${HOME}" 2>/dev/null | tail -1
echo

# ---------------------------------------------------------------------------
# 3. the environment
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 3. the environment"
echo "========================================================================"
hr
BASE_PY="$(command -v python3 || command -v python)"
echo "    the base python: ${BASE_PY} ($(${BASE_PY} -V 2>&1))"
echo

VENV_DIR="${ENV_ROOT}/venvs/nl2mp"

# The working recipe on a Debian box without python3-venv:
#   pip install --user virtualenv
#   python3 -m virtualenv <dir>
# virtualenv carries its own pip, so ensurepip is never needed.
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "    installing virtualenv with pip --user"
  rm -rf "${VENV_DIR}"
  if ! "${BASE_PY}" -m pip install --user --no-warn-script-location -q virtualenv; then
    echo "    pip --user failed; trying without --user"
    "${BASE_PY}" -m pip install --no-warn-script-location -q virtualenv || {
      echo "    could not install virtualenv"
      exit 1
    }
  fi
  USER_BASE="$("${BASE_PY}" -c 'import site;print(site.getusersitepackages())' 2>/dev/null)"
  USER_BIN="$(dirname "${USER_BASE}")/bin"
  VENV_BIN="$(command -v virtualenv 2>/dev/null)"
  [ -x "${VENV_BIN}" ] || VENV_BIN="${USER_BIN}/virtualenv"
  if [ ! -x "${VENV_BIN}" ]; then
    echo "    virtualenv was installed but is not runnable."
    echo "    look for it:  find ${HOME} -name virtualenv -type f 2>/dev/null | head"
    exit 1
  fi
  echo "    using ${VENV_BIN}"
  "${VENV_BIN}" -p "${BASE_PY}" "${VENV_DIR}" || exit 1
else
  echo "    the environment already exists at ${VENV_DIR}"
fi

PY="${VENV_DIR}/bin/python"
if [ ! -x "${PY}" ]; then
  echo "    the environment has no python"
  exit 1
fi
echo "    python: ${PY} ($(${PY} -V 2>&1))"
echo "    pip:    ${VENV_DIR}/bin/pip"
echo

# ---------------------------------------------------------------------------
# 4. the packages
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 4. the packages"
echo "========================================================================"
hr
"${PY}" -m pip install -U pip setuptools wheel -q
echo "    pip: $("${PY}" -m pip -V 2>&1 | head -1)"

echo "    installing torch ..."
# The upper bound is not cosmetic: ``transformers`` 5.x requires torch >= 2.6
# and disables its torch backend when it finds an older one.
"${PY}" -m pip install "torch<2.6" --index-url "${TORCH_INDEX}" -q || {
  echo "    torch FAILED"
  echo "    check the CUDA version with nvidia-smi, then try one of:"
  echo "      https://download.pytorch.org/whl/cu118"
  echo "      https://download.pytorch.org/whl/cu121"
  echo "      https://download.pytorch.org/whl/cu124"
  exit 1
}
echo "    torch: $("${PY}" -c 'import torch; print(torch.__version__)' 2>&1)"

echo "    installing the training stack ..."
# The versions are pinned on purpose.  ``transformers`` 5.x requires torch
# >= 2.6 and silently disables its whole torch backend when it finds an
# older torch, which shows up much later as
#   ImportError: LlamaForCausalLM requires the PyTorch library but it was
#   not found in your environment
# The last 4.x release (4.57.6) works with torch 2.5 and already accepts the
# modern ``dtype=`` keyword, so the compatibility layer in
# ``src/nl2mp/training/compat.py`` finds a valid spelling everywhere.
"${PY}" -m pip install -q \
  "transformers>=4.56,<5" "peft>=0.13,<0.18" "trl>=0.9,<0.25" \
  "datasets>=2.19,<4" "accelerate>=1.0,<1.5" \
  "safetensors>=0.4" "numpy>=1.24" "sympy>=1.12" \
  "scipy>=1.11" "pulp>=2.7" "pytest>=7.4" "pytest-timeout>=2.2" || {
  echo "    the training stack FAILED"
  exit 1
}
echo "    done"
echo
echo "    the versions that matter:"
"${PY}" - <<'PYVER' 2>/dev/null || true
import importlib.metadata as md
for name in ("torch", "transformers", "peft", "trl", "datasets", "numpy"):
    try:
        print(f"      {name:14s} {md.version(name)}")
    except Exception:
        print(f"      {name:14s} (not installed)")
PYVER
echo

# ---------------------------------------------------------------------------
# 5. the project
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 5. the project"
echo "========================================================================"
hr
if ! "${PY}" -m pip install -e . --no-build-isolation -q; then
  echo "    the editable install failed; trying the plain one"
  "${PY}" -m pip install . --no-build-isolation -q || {
    echo "    both failed; using PYTHONPATH"
    export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
  }
fi

echo
"${PY}" -c "
import nl2mp, sys
print('    import nl2mp   OK')
print('    location      ', nl2mp.__file__)
print('    python         ', sys.executable)
" || {
  echo
  echo "    nl2mp is still not importable."
  exit 1
}
echo

echo "    the test suite:"
"${PY}" -m pytest tests -q 2>&1 | tail -4
echo

echo "========================================================================"
echo " ready"
echo "========================================================================"
echo
echo "  to use it in a new shell:"
echo "      source ${VENV_DIR}/bin/activate"
echo
echo "  the pip cache is on ${PIP_CACHE_DIR}, not in the home directory."
echo
