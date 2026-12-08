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

echo "========================================================================"
echo " the project: ${ROOT}"
echo "========================================================================"
echo

# ---------------------------------------------------------------------------
# 1. the interpreter
# ---------------------------------------------------------------------------
PY=""
if command -v conda >/dev/null 2>&1; then
  echo "--- 1a  the conda environment '${ENV_NAME}'"
  # shellcheck disable=SC1091
  if [ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]; then
    . "${HOME}/miniforge3/etc/profile.d/conda.sh"
  elif [ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]; then
    . "${HOME}/anaconda3/etc/profile.d/conda.sh"
  elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
    . "${HOME}/miniconda3/etc/profile.d/conda.sh"
  fi

  if conda env list 2>/dev/null | grep -qE "^${ENV_NAME}[[:space:]]"; then
    echo "    it already exists"
  else
    echo "    creating it (python 3.11)"
    conda create -n "${ENV_NAME}" python=3.11 -y || exit 1
  fi
  conda activate "${ENV_NAME}" || exit 1
  PY="python"
  echo "    active: $(python -V 2>&1)  at $(command -v python)"
elif [ -d "${ROOT}/.venv" ]; then
  echo "--- 1b  the virtual environment in the project directory"
  # shellcheck disable=SC1091
  . "${ROOT}/.venv/bin/activate"
  PY="python"
else
  echo "--- 1c  no conda and no virtual environment; using the system python"
  PY="python3"
  command -v "${PY}" >/dev/null 2>&1 || PY="python"
  echo "    $(command -v ${PY}) -> $(${PY} -V 2>&1)"
  echo
  echo "    NOTE: the system python is often shared and read-only.  If the"
  echo "    install below fails with a permission error, create a venv first:"
  echo "      ${PY} -m venv ${ROOT}/.venv && source ${ROOT}/.venv/bin/activate"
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
  echo "    installing torch from ${TORCH_INDEX}"
  ${PY} -m pip install torch --index-url "${TORCH_INDEX}" -q || {
    echo "    FAILED.  Check the CUDA version with nvidia-smi and pick the"
    echo "    matching index url (cu118 / cu121 / cu124)."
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
echo "  if you open a new shell, activate it again:"
if command -v conda >/dev/null 2>&1; then
  echo "      conda activate ${ENV_NAME}"
else
  echo "      source ${ROOT}/.venv/bin/activate"
fi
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
