#!/usr/bin/env bash
# Diagnose why `pip install -e .` did not put the nl2mp package on the path.
#
# Usage:  bash scripts/diagnose_install.sh
#
# It answers four questions:
#   1. which python is running, and where is it
#   2. which pip belongs to that python
#   3. is nl2mp importable from that python
#   4. what does the editable install look like on disk

set -u

ROOT="${1:-$(pwd)}"
cd "${ROOT}" || exit 1

hr() { printf '%s\n' "------------------------------------------------------------------------"; }

echo "========================================================================"
echo " 1. the interpreter"
echo "========================================================================"
hr
echo "  which python : $(command -v python 2>/dev/null || echo 'NOT FOUND')"
echo "  python -V    : $(python -V 2>&1)"
echo "  python path  : $(python -c 'import sys; print(sys.executable)' 2>&1)"
echo "  sys.prefix   : $(python -c 'import sys; print(sys.prefix)' 2>&1)"
echo "  is a venv    : $(python -c 'import sys; print(sys.prefix != sys.base_prefix)' 2>&1)"
echo "  CONDA_DEFAULT_ENV : ${CONDA_DEFAULT_ENV:-<none>}"
echo "  VIRTUAL_ENV       : ${VIRTUAL_ENV:-<none>}"
echo

echo "========================================================================"
echo " 2. the pip"
echo "========================================================================"
hr
echo "  which pip    : $(command -v pip 2>/dev/null || echo 'NOT FOUND')"
echo "  which pip3   : $(command -v pip3 2>/dev/null || echo 'NOT FOUND')"
echo "  pip -V       : $(pip -V 2>&1 | head -1)"
echo "  python -m pip:"
python -m pip -V 2>&1 | head -2 | sed 's/^/      /'
echo

echo "========================================================================"
echo " 3. can python import nl2mp?"
echo "========================================================================"
hr
if python -c "import nl2mp; print('  YES', nl2mp.__file__)" 2>&1; then
  :
else
  echo "  NO -- this is the problem."
fi
echo
echo "  what does python actually see on sys.path?"
python -c "import sys; [print('      ', p) for p in sys.path]" 2>&1 | head -20
echo
echo "  is the source tree there?"
if [ -d "src/nl2mp" ]; then
  echo "      src/nl2mp exists ($(find src/nl2mp -name '*.py' | wc -l) python files)"
else
  echo "      src/nl2mp IS MISSING -- the code was not transferred completely"
fi
echo

echo "========================================================================"
echo " 4. the installed metadata"
echo "========================================================================"
hr
echo "  the site-packages entries that mention nl2mp:"
python - <<'PY' 2>&1 | sed 's/^/    /'
import site, sys, glob, os
paths = []
try:
    paths.extend(site.getsitepackages())
except Exception:
    pass
try:
    paths.append(site.getusersitepackages())
except Exception:
    pass
hits = []
for p in paths:
    if not p or not os.path.isdir(p):
        continue
    for pat in ("nl2mp", "nl2mp*.pth", "nl2mp*.egg-link", "__editable__*nl2mp*", "nl2mp*.dist-info"):
        hits.extend(glob.glob(os.path.join(p, pat)))
if hits:
    for h in sorted(hits):
        print(h)
        if h.endswith(".pth") or h.endswith(".egg-link"):
            try:
                with open(h, "r", encoding="utf-8") as f:
                    for line in f.read().splitlines()[:5]:
                        print("      ->", line)
            except Exception as e:
                print("      (unreadable:", e, ")")
else:
    print("nothing -- nl2mp was never installed into this interpreter")
PY
echo

echo "========================================================================"
echo " the fix"
echo "========================================================================"
hr
cat <<'TXT'
  The reliable fix is to install with the interpreter that will run the code:

      python -m pip install -e . --no-build-isolation

  Note the `python -m pip` form.  A bare `pip` may belong to a different
  interpreter, which is the usual cause of "No module named nl2mp".

  If it still fails, install without editable mode:

      python -m pip install . --no-build-isolation

  Or skip the install altogether and put the source tree on the path:

      export PYTHONPATH=$(pwd)/src:$PYTHONPATH

  And check it worked:

      python -c "import nl2mp; print(nl2mp.__file__)"
TXT

echo
