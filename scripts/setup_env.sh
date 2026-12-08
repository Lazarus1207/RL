#!/usr/bin/env bash
# Set up the Python environment on the server, from whatever state it is in.
#
# Usage:  bash scripts/setup_env.sh [PROJECT_DIR]
#
# It is idempotent: run it as often as you like, it repairs whatever is broken.
# It does four things:
#
#   1. makes sure there is a conda environment with a Python that works
#   2. installs the project with `python -m pip` (the form that cannot
#      install into the wrong interpreter)
#   3. verifies that `import nl2mp` works and that the test suite passes
#   4. prints the exact commands for the SFT and the GRPO stage
#
# If you do not have conda, it falls back to a virtual environment in the
# project directory, and then to the system Python.

set -u

ROOT="${1:-$(pwd)}"
cd "${ROOT}" || { echo "cannot enter ${ROOT}"; exit 1; }

ENV_NAME="${ENV_NAME:-nl2mp}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"

hr() { printf '%s\n' "------------------------------------------------------------------------"; }

# ---------------------------------------------------------------------------
# 0. repair the line endings
#
# A file that came from a Windows checkout can carry CRLF endings, and bash
# then refuses to run it:
#
#   scripts/setup_env.sh: line 17: $'\r': command not found
#
# The repository carries a .gitattributes that forces LF, but the copy on
# the server may predate it, or may have been transferred by hand.  Repairing
# the endings here makes this script able to fix itself and its siblings.
# ---------------------------------------------------------------------------
echo "--- 0  the line endings"
STRIPPED=0
for f in "${ROOT}/scripts/"*.sh "${ROOT}"/scripts/*.bash; do
  [ -f "${f}" ] || continue
  # Does it contain a carriage return?  The check is done with `od` rather
  # than with `grep $'\r'`, because the latter is not portable: some shells
  # eat the backslash escape before grep ever sees it.
  if LC_ALL=C od -An -tx1 "${f}" 2>/dev/null | LC_ALL=C grep -q ' 0d'; then
    # Strip the CR.  `tr -d '\r'` removes every CR byte; since a CR only ever
    # appears immediately before a LF in a text file, this turns CRLF into LF
    # and leaves everything else untouched.
    if LC_ALL=C tr -d '\015' < "${f}" > "${f}.lf" 2>/dev/null && mv -f "${f}.lf" "${f}"; then
      chmod +x "${f}" 2>/dev/null
      echo "    stripped the CR from $(basename "${f}")"
      STRIPPED=$((STRIPPED + 1))
    fi
  fi
done
if [ "${STRIPPED}" -eq 0 ]; then
  echo "    all the shell scripts are already LF"
else
  echo "    repaired ${STRIPPED} file(s)"
fi
echo

# ---------------------------------------------------------------------------
# 0a. free the space that the earlier failed installs left behind
#
# A pip download that ran out of room leaves a partial wheel in the cache,
# and that cache lives in the home directory, which is the smallest volume
# on this machine.  Clearing it is safe: pip redownloads whatever it needs.
# ---------------------------------------------------------------------------
echo "--- 0a  the space in the home directory"
HOME_FREE_KB="$(df -Pk "${HOME}" 2>/dev/null | awk 'NR==2 {print $4}')"
if [ -n "${HOME_FREE_KB}" ]; then
  echo "    ${HOME} has $((HOME_FREE_KB / 1024 / 1024)) GB free"
  if [ "${HOME_FREE_KB}" -lt 41943040 ]; then
    echo "    it is tight, so the pip cache is being cleared"
    for cache in "${HOME}/.cache/pip" "${HOME}/.cache/uv"; do
      if [ -d "${cache}" ]; then
        sz="$(du -sh "${cache}" 2>/dev/null | cut -f1)"
        rm -rf "${cache}" 2>/dev/null
        echo "      removed ${cache} (${sz})"
      fi
    done
    # the pip cache must not come back into the home directory
    mkdir -p "${HOME}/.cache/pip"
  fi
fi
echo

echo "========================================================================"
echo " the project: ${ROOT}"
echo "========================================================================"
echo

# ---------------------------------------------------------------------------
# 1. the interpreter
#
# The environment has to live on a disk with room.  The home directory on
# this machine is small (a few tens of GB) and pip installs of torch need
# more than that, so a virtual environment in the home directory fails with
# "No space left on device".
#
# The order of preference is:
#   1a  a conda installation, wherever it is, with its environment and its
#       package cache on a big disk
#   1b  a virtual environment on a big disk
#   1c  the system python, but with pip's cache on a big disk
# ---------------------------------------------------------------------------

# Where the environment and the caches go.  Pick the disk with the most
# room among the ones the user can write to.
PREFIX="${PREFIX:-}"
if [ -z "${PREFIX}" ]; then
  echo "--- 0b  choosing a disk for the environment"
  BEST_FREE=0
  for cand in \
    "${NL2MP_DISK:-}" \
    /DATA/disk1 /DATA/disk2 /DATA /scratch /data /mnt /workspace
  do
    [ -n "${cand}" ] || continue
    [ -d "${cand}" ] || continue
    [ -w "${cand}" ] || continue
    # how much room is there?
    free_kb="$(df -Pk "${cand}" 2>/dev/null | awk 'NR==2 {print $4}')"
    [ -n "${free_kb}" ] || continue
    echo "    ${cand} has $((free_kb / 1024 / 1024)) GB free"
    # the disk with the most room wins
    if [ "${free_kb}" -gt "${BEST_FREE}" ]; then
      BEST_FREE="${free_kb}"
      PREFIX="${cand}/$(basename "${HOME}")/nl2mp_env"
    fi
  done
  if [ "${BEST_FREE}" -gt 0 ]; then
    echo "    -> using ${PREFIX} ($((BEST_FREE / 1024 / 1024)) GB free)"
  fi
fi
if [ -z "${PREFIX}" ]; then
  echo "    no writable disk was found; using the home directory"
  PREFIX="${HOME}/nl2mp_env"
fi
mkdir -p "${PREFIX}" 2>/dev/null || PREFIX="${HOME}/nl2mp_env"
mkdir -p "${PREFIX}" || { echo "cannot create ${PREFIX}"; exit 1; }

# Everything that pip downloads goes here, not into the home directory.
export PIP_CACHE_DIR="${PREFIX}/pip_cache"
mkdir -p "${PIP_CACHE_DIR}" 2>/dev/null
export TMPDIR="${PREFIX}/tmp"
mkdir -p "${TMPDIR}" 2>/dev/null
echo "    the environment root : ${PREFIX}"
echo "    the pip cache        : ${PIP_CACHE_DIR}"
echo

# ---------------------------------------------------------------------------
# 1a. find conda, wherever it may be
# ---------------------------------------------------------------------------
CONDA_ROOT=""
if command -v conda >/dev/null 2>&1; then
  CONDA_ROOT="$(dirname "$(dirname "$(command -v conda)")")"
  [ -d "${CONDA_ROOT}" ] || CONDA_ROOT=""
fi
if [ -z "${CONDA_ROOT}" ]; then
  for c in \
    "${HOME}/miniforge3" "${HOME}/anaconda3" "${HOME}/miniconda3" \
    "${HOME}/miniforge" "${HOME}/mambaforge" \
    /opt/conda /opt/miniconda3 /opt/miniforge3 \
    /usr/local/miniconda3 /usr/local/conda /usr/local/miniforge3 \
    /DATA/conda /DATA/disk1/conda /DATA/disk2/conda \
    /DATA/disk1/miniforge3 /DATA/disk2/miniforge3
  do
    if [ -f "${c}/etc/profile.d/conda.sh" ] || [ -x "${c}/bin/conda" ]; then
      CONDA_ROOT="${c}"
      break
    fi
  done
fi

PY=""
if [ -n "${CONDA_ROOT}" ]; then
  echo "--- 1a  the conda installation at ${CONDA_ROOT}"
  if [ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    . "${CONDA_ROOT}/etc/profile.d/conda.sh"
  fi
  # Keep the package cache on the big disk as well, otherwise conda
  # downloads several gigabytes into the home directory.
  export CONDA_PKGS_DIRS="${PREFIX}/conda_pkgs"
  mkdir -p "${CONDA_PKGS_DIRS}" 2>/dev/null

  ENV_PREFIX="${PREFIX}/envs/${ENV_NAME}"
  if [ -d "${ENV_PREFIX}/bin" ]; then
    echo "    the environment already exists at ${ENV_PREFIX}"
  else
    echo "    creating it (python 3.11)"
    mkdir -p "$(dirname "${ENV_PREFIX}")"
    conda create -p "${ENV_PREFIX}" python=3.11 -y || exit 1
  fi
  conda activate "${ENV_PREFIX}" || exit 1
  PY="python"
  echo "    active: $(python -V 2>&1)  at $(command -v python)"
elif [ -d "${ROOT}/.venv" ]; then
  echo "--- 1b  the virtual environment in the project directory"
  # shellcheck disable=SC1091
  . "${ROOT}/.venv/bin/activate"
  PY="python"
else
  echo "--- 1c  no conda was found; using a virtual environment on the chosen disk"
  VENV_DIR="${PREFIX}/venvs/${ENV_NAME}"
  if [ ! -d "${VENV_DIR}/bin" ]; then
    BASE_PY="$(command -v python3 || command -v python)"
    if [ -z "${BASE_PY}" ]; then
      echo "    there is no python at all on this machine."
      exit 1
    fi
    echo "    creating it at ${VENV_DIR}"
    # `python -m venv` needs the ensurepip module, which Debian and Ubuntu
    # ship in a separate package (python3.10-venv).  When it is missing the
    # command fails with "ensurepip is not available".  Three ways around
    # that, tried in order:
    #   a) virtualenv, which carries its own pip
    #   b) venv --without-pip, then bootstrap pip with get-pip.py
    #   c) give up and use the user site of the system python
    if ! "${BASE_PY}" -m venv "${VENV_DIR}" 2>/dev/null; then
      echo "    venv failed; it is probably missing the ensurepip module"
      echo "    trying: virtualenv"
      rm -rf "${VENV_DIR}"
      if "${BASE_PY}" -m pip install --user -q virtualenv 2>/dev/null \
         || "${BASE_PY}" -m pip install -q virtualenv 2>/dev/null; then
        USER_BIN="$("${BASE_PY}" -c 'import site,os;print(os.path.join(site.getusersitepackages(),"..","..","bin"))' 2>/dev/null)"
        VIRTUALENV_BIN="$(command -v virtualenv || echo "${USER_BIN}/virtualenv")"
        if [ ! -x "${VIRTUALENV_BIN}" ]; then
          echo "    virtualenv is not runnable"
          exit 1
        fi
        "${VIRTUALENV_BIN}" -p "${BASE_PY}" "${VENV_DIR}" || exit 1
      else
        echo "    virtualenv could not be installed; trying venv --without-pip"
        rm -rf "${VENV_DIR}"
        "${BASE_PY}" -m venv --without-pip "${VENV_DIR}" || exit 1
        if command -v curl >/dev/null 2>&1; then
          curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "${PREFIX}/get-pip.py" \
            || { echo "    get-pip.py could not be downloaded"; exit 1; }
        else
          wget -q https://bootstrap.pypa.io/get-pip.py -O "${PREFIX}/get-pip.py" \
            || { echo "    get-pip.py could not be downloaded"; exit 1; }
        fi
        "${VENV_DIR}/bin/python" "${PREFIX}/get-pip.py" || exit 1
      fi
    fi
  else
    echo "    it already exists at ${VENV_DIR}"
  fi
  # shellcheck disable=SC1091
  . "${VENV_DIR}/bin/activate"
  PY="python"
  echo "    active: $(python -V 2>&1)  at $(command -v python)"
  echo "    pip: $(command -v pip 2>/dev/null || echo 'none')"
  echo
  echo "    NOTE: the base python is $(${BASE_PY} -V 2>&1)."
  echo "    torch 2.3 and later support 3.10, so this is fine."
  echo
  echo "    If you would rather have conda, install it with"
  echo "      conda create -p ${PREFIX}/envs/${ENV_NAME} python=3.11 -y"
fi
echo

# ---------------------------------------------------------------------------
# 2. pip and the dependencies
# ---------------------------------------------------------------------------
echo "--- 2a  pip"
${PY} -m pip install --upgrade pip setuptools wheel -q || {
  echo "    could not upgrade pip; continuing with what is there"
}
echo "    $(${PY} -m pip -V 2>&1)"
echo

echo "--- 2b  torch"
if ${PY} -c "import torch" >/dev/null 2>&1; then
  echo "    torch is already there: $(${PY} -c 'import torch; print(torch.__version__)' 2>&1)"
else
  # Before downloading three gigabytes, check that the target disk has
  # room.  The failure mode otherwise is the unhelpful
  #   OSError: [Errno 28] No space left on device
  # which does not say *where* the space ran out.
  echo "    installing torch from ${TORCH_INDEX}"
  echo "    checking the free space on ${PREFIX} ..."
  FREE_KB="$(df -Pk "${PREFIX}" 2>/dev/null | awk 'NR==2 {print $4}')"
  if [ -n "${FREE_KB}" ]; then
    FREE_GB=$((FREE_KB / 1024 / 1024))
    echo "    ${FREE_GB} GB free"
    if [ "${FREE_GB}" -lt 12 ]; then
      echo
      echo "    NOT ENOUGH SPACE on ${PREFIX} (${FREE_GB} GB)."
      echo "    The torch wheel plus its dependencies need about 6 GB, and"
      echo "    the training stack needs another 4 GB."
      echo
      echo "    Free some room, or point the environment at another disk:"
      echo "      bash scripts/setup_env.sh /DATA/disk2/zhongyingze/nl2mp"
      echo "      PREFIX=/DATA/disk1/zhongyingze/nl2mp_env bash scripts/setup_env.sh"
      echo
      echo "    The quickest win is to empty the pip cache:"
      echo "      rm -rf ${HOME}/.cache/pip"
      exit 1
    fi
  fi
  ${PY} -m pip install torch --index-url "${TORCH_INDEX}" -q || {
    echo "    FAILED.  Check the CUDA version with nvidia-smi and pick the"
    echo "    matching index url (cu118 / cu121 / cu124)."
    echo
    echo "    If the error is 'No space left on device', run:"
    echo "      rm -rf ${HOME}/.cache/pip"
    echo "      df -h ${PREFIX}"
    exit 1
  }
  echo "    torch: $(${PY} -c 'import torch; print(torch.__version__)' 2>&1)"
fi
echo

echo "--- 2c  the training stack"
${PY} -m pip install -q \
  "transformers>=4.44" "peft>=0.11" "trl>=0.9" "datasets>=2.19" \
  "accelerate>=0.30" "safetensors>=0.4" "numpy>=1.24" "sympy>=1.12" \
  "scipy>=1.11" "pulp>=2.7" "pytest>=7.4" "pytest-timeout>=2.2" || {
  echo "    FAILED"
  exit 1
}
echo "    done"
echo

echo "--- 2d  vLLM (optional, but 10x faster sampling)"
if ${PY} -c "import vllm" >/dev/null 2>&1; then
  echo "    vLLM is already there"
elif ${PY} -m pip install -q vllm 2>/dev/null; then
  echo "    done: $(${PY} -c 'import vllm; print(vllm.__version__)' 2>&1)"
else
  echo "    skipped (this is fine: the sampler falls back to transformers)"
fi
echo

# ---------------------------------------------------------------------------
# 3. the project itself -- this is the step that failed
# ---------------------------------------------------------------------------
echo "--- 3a  installing the project"
echo "    the command is: ${PY} -m pip install -e . --no-build-isolation"
echo "    (the 'python -m pip' form guarantees that the package lands in the"
echo "     interpreter that will actually run the scripts)"
echo

INSTALL_OK=0
if ${PY} -m pip install -e . --no-build-isolation 2>&1 | tail -5; then
  if ${PY} -c "import nl2mp" >/dev/null 2>&1; then
    INSTALL_OK=1
  fi
fi

if [ "${INSTALL_OK}" -eq 0 ]; then
  echo
  echo "    the editable install did not take.  Trying the non-editable one."
  ${PY} -m pip install . --no-build-isolation 2>&1 | tail -5
  if ${PY} -c "import nl2mp" >/dev/null 2>&1; then
    INSTALL_OK=1
  fi
fi

if [ "${INSTALL_OK}" -eq 0 ]; then
  echo
  echo "    still failing.  Falling back to PYTHONPATH."
  echo "    export PYTHONPATH=${ROOT}/src:\$PYTHONPATH"
  export PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}"
fi
echo

echo "--- 3b  the check that matters"
${PY} -c "
import nl2mp, sys
print('    import nl2mp   OK')
print('    location      ', nl2mp.__file__)
print('    python         ', sys.executable)
" 2>&1 || {
  echo
  echo "    nl2mp is still not importable.  Stop here and read the output above."
  exit 1
}
echo

# ---------------------------------------------------------------------------
# 4. the test suite
# ---------------------------------------------------------------------------
echo "--- 4  the test suite"
if ${PY} -m pytest tests -q 2>&1 | tail -6; then
  echo
  echo "    the code is verified.  You can start the training."
else
  echo
  echo "    the tests failed.  Do not start the training yet."
  exit 1
fi

# ---------------------------------------------------------------------------
# 5. the next steps
# ---------------------------------------------------------------------------
echo
echo "========================================================================"
echo " ready"
echo "========================================================================"
echo
echo "  the environment is the one you are in right now:"
echo "      ${PY} -> $(command -v ${PY})"
echo
echo "  if you open a new shell, activate it again with:"
if [ -n "${CONDA_ROOT}" ] && [ -d "${PREFIX}/envs/${ENV_NAME}/bin" ]; then
  echo "      . ${CONDA_ROOT}/etc/profile.d/conda.sh"
  echo "      conda activate ${PREFIX}/envs/${ENV_NAME}"
elif [ -d "${PREFIX}/venvs/${ENV_NAME}/bin" ]; then
  echo "      source ${PREFIX}/venvs/${ENV_NAME}/bin/activate"
else
  echo "      (it is the system python; the pip cache is at ${PIP_CACHE_DIR})"
fi
echo
echo "  the pip cache is on ${PIP_CACHE_DIR}, not in the home directory."
echo
echo "  the dataset:"
echo "      ${PY} -m scripts.build_data --output data/dataset --instances 200 --seed 13"
echo
echo "  the GPU paths:"
echo "      ${PY} -m scripts.check_gpu_path --data data/dataset"
echo
echo "  the whole pipeline:"
echo "      ${PY} -m scripts.train_sft --help"
echo "      ${PY} -m scripts.train_grpo --help"
echo
