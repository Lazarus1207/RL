#!/usr/bin/env bash
# Find where the space is and where conda actually lives.
#
# Usage:  bash scripts/where_is_everything.sh
#
# It answers:
#   1. how much room is left in the home directory and on every disk
#   2. how big the python installation and its caches are
#   3. where conda really is (it is often not in ~/miniforge3)
#   4. where the pip cache is, and how big it is

set -u

hr() { printf '%s\n' "------------------------------------------------------------------------"; }

echo "========================================================================"
echo " 1. the space"
echo "========================================================================"
hr
df -h 2>/dev/null | grep -vE '^(tmpfs|devtmpfs|overlay|shm)' | head -20
echo
echo "  the home directory:"
du -sh "${HOME}" 2>/dev/null
echo
echo "  the biggest things in the home directory:"
du -sh -- "${HOME}"/* "${HOME}"/.[!.]* 2>/dev/null | sort -hr | head -15
echo

echo "========================================================================"
echo " 2. the python that pip is using"
echo "========================================================================"
hr
echo "  which python3 : $(command -v python3 2>/dev/null)"
echo "  python3 -V     : $(python3 -V 2>&1)"
echo "  which pip      : $(command -v pip 2>/dev/null)"
echo "  pip -V         : $(pip -V 2>&1 | head -1)"
echo "  PYTHONUSERBASE : ${PYTHONUSERBASE:-<unset>}"
echo "  site-packages  : $(python3 -c 'import site; print(site.getusersitepackages())' 2>&1)"
echo
echo "  the size of the user site-packages:"
du -sh "$(python3 -c 'import site; print(site.getusersitepackages())' 2>/dev/null)" 2>/dev/null
echo

echo "========================================================================"
echo " 3. the pip cache"
echo "========================================================================"
hr
PIP_CACHE="${PIP_CACHE_DIR:-${HOME}/.cache/pip}"
if [ -d "${PIP_CACHE}" ]; then
  echo "  ${PIP_CACHE}"
  du -sh "${PIP_CACHE}" 2>/dev/null
  echo
  echo "  it is safe to delete it:  rm -rf ${PIP_CACHE}"
else
  echo "  no cache at ${PIP_CACHE}"
fi
echo

echo "========================================================================"
echo " 4. where is conda really?"
echo "========================================================================"
hr
echo "  conda on the PATH: $(command -v conda 2>/dev/null || echo 'NOT FOUND')"
echo
echo "  searching the usual places:"
for c in \
  "${HOME}/miniforge3" "${HOME}/anaconda3" "${HOME}/miniconda3" \
  "${HOME}/miniforge" "${HOME}/mambaforge" "${HOME}/micromamba" \
  /opt/conda /opt/miniconda3 /opt/miniforge3 /usr/local/miniconda3 \
  /usr/local/conda /usr/local/miniforge3 \
  /DATA/disk1/conda /DATA/disk2/conda
do
  if [ -d "$c" ]; then
    echo "    FOUND  $c"
    if [ -f "$c/etc/profile.d/conda.sh" ]; then
      echo "            has etc/profile.d/conda.sh  <- usable"
    fi
    if [ -x "$c/bin/conda" ]; then
      echo "            has bin/conda  <- usable"
    fi
  fi
done
echo
echo "  searching the shared disks (one level deep):"
for base in /DATA/disk1 /DATA/disk2 /DATA /home; do
  [ -d "$base" ] || continue
  for c in "$base"/*conda* "$base"/*forge* "$base"/*/miniforge3 "$base"/*/anaconda3; do
    if [ -d "$c" ] && [ -x "${c}/bin/conda" ]; then
      echo "    FOUND  $c"
    fi
  done
done
echo
echo "  searching the whole home directory for a conda binary:"
find "${HOME}" -maxdepth 4 -name conda -type f -perm -u+x 2>/dev/null | head -10
echo
echo "  the conda binaries that are on the PATH:"
for c in $(compgen -c conda 2>/dev/null | sort -u | head -5); do
  echo "    ${c} -> $(command -v ${c})"
done
echo

echo "========================================================================"
echo " 5. what to do about it"
echo "========================================================================"
hr
cat <<'TXT'
  The torch install failed with "No space left on device".  That is almost
  certainly the pip cache or the user site-packages filling the home
  directory, which is often a small quota-limited volume.

  Step 1  free the space:

      rm -rf ~/.cache/pip
      pip cache purge 2>/dev/null
      du -sh ~/.local ~/.cache 2>/dev/null

  Step 2  point pip at one of the data disks instead of the home directory:

      export PIP_CACHE_DIR=/DATA/disk2/zhongyingze/.cache/pip
      mkdir -p "$PIP_CACHE_DIR"

  Step 3  and if a virtual environment is used, put it on the disk too:

      python3 -m venv --copies /DATA/disk2/zhongyingze/venvs/nl2mp
      source /DATA/disk2/zhongyingze/venvs/nl2mp/bin/activate

  If conda exists somewhere (the search above will show where), then instead:

      export CONDA_PKGS_DIRS=/DATA/disk2/zhongyingze/.conda/pkgs
      conda create -p /DATA/disk2/zhongyingze/venvs/nl2mp python=3.11 -y
      conda activate /DATA/disk2/zhongyingze/venvs/nl2mp

  Either way, the conda or the venv must live on a disk with room, not on
  the home directory.
TXT

echo
