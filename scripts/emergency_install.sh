#!/usr/bin/env bash
# The emergency installer: no setup_env.sh, no conda, no assumptions.
#
# Usage:  bash scripts/emergency_install.sh
#
# It is deliberately simple and hard to break:
#   1. it works out which disk has the most room and puts everything there
#   2. it makes a virtual environment (conda is used only if it is found)
#   3. it points pip's cache at the disk as well, so the home directory
#      never fills up
#   4. it installs the project and checks that it works
#
# Run this if scripts/setup_env.sh is not on the server yet.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"

hr() { printf '%s\n' "----------------------------------------------------------------------"; }

echo "========================================================================"
echo " 0. the disks"
echo "========================================================================"
hr
df -h 2>/dev/null | grep -vE '^(tmpfs|devtmpfs|overlay|shm)' | head -15
echo

# ---------------------------------------------------------------------------
# 1. choose the disk with the most room that we can write to
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 1. choosing where to put things"
echo "========================================================================"
hr
BEST=""
BEST_FREE=0
for cand in "${NL2MP_DISK:-}" /DATA/disk1 /DATA/disk2 /DATA /scratch /data /mnt; do
  [ -n "${cand}" ] || continue
  [ -d "${cand}" ] || continue
  [ -w "${cand}" ] || continue
  kb="$(df -Pk "${cand}" 2>/dev/null | awk 'NR==2 {print $4}')"
  [ -n "${kb}" ] || continue
  printf "    %-16s %8d GB free  writable\n" "${cand}" "$((kb / 1024 / 1024))"
  if [ "${kb}" -gt "${BEST_FREE}" ]; then
    BEST_FREE="${kb}"
    BEST="${cand}"
  fi
done
if [ -z "${BEST}" ]; then
  echo
  echo "  No writable disk with room was found.  Everything has to go to the"
  echo "  home directory, and the install will probably run out of space."
  BEST="${HOME}"
fi
echo
echo "    chosen: ${BEST}  ($((BEST_FREE / 1024 / 1024)) GB free)"
if [ "${BEST_FREE}" -lt 20971520 ]; then
  echo
  echo "    WARNING: less than 20 GB of room on ${BEST}."
  echo "    The environment needs about 10 GB and the model weights about"
  echo "    75 GB.  If the training runs out of space, move the run directory"
  echo "    to a different disk, for example:"
  echo "      --output_dir /DATA/disk1/zhongyingze/runs"
fi
echo

# ---------------------------------------------------------------------------
# 2. clear the space that the failed install left behind
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 2. clearing the pip cache"
echo "========================================================================"
hr
for cache in "${HOME}/.cache/pip" "${HOME}/.cache/uv"; do
  if [ -d "${cache}" ]; then
    sz="$(du -sh "${cache}" 2>/dev/null | cut -f1)"
    rm -rf "${cache}" 2>/dev/null
    echo "    removed ${cache} (${sz})"
  fi
done
echo "    done"
echo

# ---------------------------------------------------------------------------
# 3. the environment
# ---------------------------------------------------------------------------
ENV_ROOT="${BEST}/$(basename "${HOME}")/nl2mp_env"
mkdir -p "${ENV_ROOT}" || exit 1
export PIP_CACHE_DIR="${ENV_ROOT}/pip_cache"
export TMPDIR="${ENV_ROOT}/tmp"
mkdir -p "${PIP_CACHE_DIR}" "${TMPDIR}"
echo "    the environment root : ${ENV_ROOT}"
echo "    the pip cache        : ${PIP_CACHE_DIR}"
echo

echo "========================================================================"
echo " 3. the interpreter"
echo "========================================================================"
hr

# Look for conda in the places it might be.
CONDA_ROOT=""
for c in \
  "${HOME}/miniforge3" "${HOME}/anaconda3" "${HOME}/miniconda3" \
  /opt/conda /opt/miniconda3 /opt/miniforge3 \
  /usr/local/miniconda3 /usr/local/conda \
  /DATA/conda /DATA/disk1/conda /DATA/disk2/conda
do
  if [ -f "${c}/etc/profile.d/conda.sh" ] || [ -x "${c}/bin/conda" ]; then
    CONDA_ROOT="${c}"
    break
  fi
done

PY=""
if [ -n "${CONDA_ROOT}" ]; then
  echo "    conda found at ${CONDA_ROOT}"
  # shellcheck disable=SC1091
  [ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ] && . "${CONDA_ROOT}/etc/profile.d/conda.sh"
  export CONDA_PKGS_DIRS="${ENV_ROOT}/conda_pkgs"
  mkdir -p "${CONDA_PKGS_DIRS}"
  ENV_PREFIX="${ENV_ROOT}/envs/nl2mp"
  if [ ! -d "${ENV_PREFIX}/bin" ]; then
    conda create -p "${ENV_PREFIX}" python=3.11 -y || exit 1
  fi
  conda activate "${ENV_PREFIX}" || exit 1
  PY="python"
else
  echo "    no conda; using a virtual environment"
  VENV_DIR="${ENV_ROOT}/venvs/nl2mp"
  BASE_PY="$(command -v python3 || command -v python)"
  if [ -z "${BASE_PY}" ]; then
    echo "    there is no python on this machine at all."
    exit 1
  fi
  echo "    the base python is ${BASE_PY} ($(${BASE_PY} -V 2>&1))"

  # `python3 -m venv` needs the ensurepip module, which the distribution
  # ships in a separate package (python3.10-venv on Debian and Ubuntu).
  # When that package is missing, `venv` fails with
  #   "ensurepip is not available"
  # There are three ways around it, tried in order:
  #   a) virtualenv, which bundles its own pip and does not need ensurepip
  #   b) venv --without-pip, followed by a manual bootstrap of pip
  #   c) install the packages straight into the user site with --user
  if [ ! -d "${VENV_DIR}/bin" ]; then
    echo "    trying: python -m venv"
    if ! "${BASE_PY}" -m venv "${VENV_DIR}" 2>/dev/null; then
      echo "    venv failed (probably no ensurepip).  Trying: virtualenv"
      rm -rf "${VENV_DIR}"
      if "${BASE_PY}" -m pip install --user -q virtualenv 2>/dev/null \
         || "${BASE_PY}" -m pip install -q virtualenv 2>/dev/null; then
        USER_BIN="$("${BASE_PY}" -c 'import site,os;print(os.path.join(site.getusersitepackages(),"..","..","bin"))' 2>/dev/null)"
        VIRTUALENV_BIN="$(command -v virtualenv || echo "${USER_BIN}/virtualenv")"
        if [ -x "${VIRTUALENV_BIN}" ]; then
          "${VIRTUALENV_BIN}" -p "${BASE_PY}" "${VENV_DIR}" || exit 1
        else
          echo "    virtualenv is not runnable either"
          exit 1
        fi
      else
        echo "    virtualenv could not be installed."
        echo "    trying: venv --without-pip plus a manual pip bootstrap"
        rm -rf "${VENV_DIR}"
        "${BASE_PY}" -m venv --without-pip "${VENV_DIR}" || exit 1
        # get-pip.py does not need ensurepip
        curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "${ENV_ROOT}/get-pip.py" \
          || wget -q https://bootstrap.pypa.io/get-pip.py -O "${ENV_ROOT}/get-pip.py" \
          || { echo "    get-pip.py could not be downloaded"; exit 1; }
        "${VENV_DIR}/bin/python" "${ENV_ROOT}/get-pip.py" || exit 1
      fi
    fi
  fi
  # shellcheck disable=SC1091
  . "${VENV_DIR}/bin/activate"
  PY="python"
  echo "    pip in the environment: $(command -v pip 2>/dev/null || echo 'none')"
fi
echo "    active: $(command -v ${PY})  ->  $($(${PY} -V 2>&1))"
echo

# ---------------------------------------------------------------------------
# 4. the packages
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 4. the packages"
echo "========================================================================"
hr
${PY} -m pip install -U pip setuptools wheel -q
echo "    pip: $(${PY} -m pip -V 2>&1 | head -1)"

echo "    the free space before torch:"
df -h "${ENV_ROOT}" 2>/dev/null | tail -1

echo "    installing torch (this is the big one, about 2.5 GB)..."
# The upper bound is not cosmetic: ``transformers`` 5.x requires torch >= 2.6
# and disables its torch backend when it finds an older one.
${PY} -m pip install "torch<2.6" --index-url "${TORCH_INDEX}" -q || {
  echo "    FAILED."
  echo "    If the error mentions 'No space left on device', check:"
  echo "      df -h ${ENV_ROOT} ${HOME}"
  echo "    and try a different disk:"
  echo "      NL2MP_DISK=/DATA/disk1 bash scripts/emergency_install.sh"
  exit 1
}
echo "    torch: $(${PY} -c 'import torch; print(torch.__version__)' 2>&1)"

echo "    installing the training stack..."
# The versions are pinned on purpose.  ``transformers`` 5.x requires torch
# >= 2.6 and silently disables its whole torch backend when it finds an
# older torch, which shows up much later as
#   ImportError: LlamaForCausalLM requires the PyTorch library but it was
#   not found in your environment
# The last 4.x release (4.57.6) works with torch 2.5 and already accepts the
# modern ``dtype=`` keyword, so the compatibility layer in
# ``src/nl2mp/training/compat.py`` finds a valid spelling everywhere.
${PY} -m pip install -q \
  "transformers>=4.56,<5" "peft>=0.13,<0.18" "trl>=0.9,<0.25" \
  "datasets>=2.19,<4" "accelerate>=1.0,<1.5" \
  "safetensors>=0.4" "numpy>=1.24" "sympy>=1.12" \
  "scipy>=1.11" "pulp>=2.7" "pytest>=7.4" "pytest-timeout>=2.2" || {
  echo "    FAILED"
  exit 1
}
echo "    done"
echo

# ---------------------------------------------------------------------------
# 5. the project
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " 5. the project"
echo "========================================================================"
hr
echo "    installing with: ${PY} -m pip install -e . --no-build-isolation"
if ! ${PY} -m pip install -e . --no-build-isolation -q; then
  echo "    the editable install failed; trying the plain one"
  ${PY} -m pip install . --no-build-isolation -q || {
    echo "    both failed; falling back to PYTHONPATH"
    export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
  }
fi

echo
${PY} -c "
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

echo "    running the test suite..."
${PY} -m pytest tests -q 2>&1 | tail -4
echo

echo "========================================================================"
echo " ready"
echo "========================================================================"
echo
echo "  to use this environment in a new shell:"
if [ -n "${CONDA_ROOT}" ]; then
  echo "      . ${CONDA_ROOT}/etc/profile.d/conda.sh"
  echo "      conda activate ${ENV_ROOT}/envs/nl2mp"
else
  echo "      source ${ENV_ROOT}/venvs/nl2mp/bin/activate"
fi
echo
echo "  or just use the full path:"
echo "      ${ENV_ROOT}/venvs/nl2mp/bin/python -m scripts.build_data ..."
echo
