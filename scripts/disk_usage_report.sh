#!/usr/bin/env bash
# Report how much space the current user occupies on each of the shared data
# disks, and whether there is room for the training run.
#
# Usage:  bash scripts/disk_usage_report.sh [disk1 disk2 ...]
#
# It prints, for each disk:
#   * the filesystem capacity
#   * the size of every top-level directory that belongs to the current user
#   * the size of the home directory
#   * a verdict on whether the run fits

set -u

# ---------------------------------------------------------------------------
# who am I, and where do I belong
# ---------------------------------------------------------------------------
USER_NAME="${USER:-$(id -un)}"
HOME_DIR="${HOME:-/home/${USER_NAME}}"

echo "========================================================================"
echo " user:    ${USER_NAME}   (uid $(id -u))"
echo " home:    ${HOME_DIR}"
echo " groups:  $(id -Gn | tr ' ' ',')"
echo "========================================================================"
echo

# ---------------------------------------------------------------------------
# which disks exist
# ---------------------------------------------------------------------------
DISKS=("$@")
if [ "${#DISKS[@]}" -eq 0 ]; then
  # take every real mount point that is not a pseudo filesystem
  while IFS= read -r d; do
    DISKS+=("${d}")
  done < <(df -h -x tmpfs -x devtmpfs -x squashfs -x overlay 2>/dev/null \
           | awk 'NR>1 && $1 ~ /^\/dev\// {print $NF}' | sort -u)
fi

if [ "${#DISKS[@]}" -eq 0 ]; then
  echo "No disk was found.  Try naming them explicitly:"
  echo "  bash scripts/disk_usage_report.sh /DATA/disk1 /DATA/disk2"
  exit 1
fi

# ---------------------------------------------------------------------------
# the home directory
# ---------------------------------------------------------------------------
echo "------------------------------------------------------------------------"
echo " the home directory"
echo "------------------------------------------------------------------------"
if [ -d "${HOME_DIR}" ]; then
  du -sh "${HOME_DIR}" 2>/dev/null
  echo
  echo "  the largest things in it:"
  du -sh -- "${HOME_DIR}"/* 2>/dev/null | sort -hr | head -15
  echo
  echo "  the hidden directories (conda and the caches):"
  du -sh -- "${HOME_DIR}"/.[!.]* 2>/dev/null | sort -hr | head -10
else
  echo "  ${HOME_DIR} does not exist"
fi
echo

# ---------------------------------------------------------------------------
# each disk
# ---------------------------------------------------------------------------
for disk in "${DISKS[@]}"; do
  echo "========================================================================"
  echo " ${disk}"
  echo "========================================================================"

  if [ ! -d "${disk}" ]; then
    echo "  (not a directory, skipping)"
    echo
    continue
  fi

  # the filesystem line
  df -h "${disk}" 2>/dev/null | tail -n 1 | awk '
    { printf "  %-28s %6s total  %6s used  %6s free  (%s used)\n",
           $6, $2, $3, $4, $5 }'

  # the inodes
  df -i "${disk}" 2>/dev/null | tail -n 1 | awk '
    { printf "  %-28s %6s inodes used, %6s free\n", "", $3, $4 }'

  # the directories that belong to this user, largest first
  echo
  echo "  the directories of ${USER_NAME} on this disk:"
  found=0
  for d in "${disk}"/*/ ; do
    [ -d "${d}" ] || continue
    # does this directory belong to the user?
    owner="$(stat -c '%U' "${d}" 2>/dev/null)"
    if [ "${owner}" = "${USER_NAME}" ]; then
      size="$(du -sh -- "${d}" 2>/dev/null | cut -f1)"
      printf '    %-10s %s\n' "${size}" "${d}"
      found=1
    fi
  done
  if [ "${found}" -eq 0 ]; then
    echo "    (no top-level directory is owned by ${USER_NAME})"
  fi

  # the deeper view: the big paths of this user, found by size first and
  # then filtered by owner.  (Scanning the whole 7 TB tree with
  # `find -user` would take a very long time, so the size comes first.)
  echo
  echo "  the biggest paths owned by ${USER_NAME} (this takes a moment):"
  for d in "${disk}"/*/ ; do
    [ -d "${d}" ] || continue
    owner="$(stat -c '%U' "${d}" 2>/dev/null)"
    [ "${owner}" = "${USER_NAME}" ] || continue
    du -sh -- "${d}" 2>/dev/null | cut -f1 | while IFS= read -r s; do
      [ -n "${s}" ] && printf '    %-10s %s\n' "${s}" "${d}"
    done
  done

  echo
  echo "  one level deeper (the subdirectories of the ones above):"
  for d in "${disk}"/*/ ; do
    [ -d "${d}" ] || continue
    owner="$(stat -c '%U' "${d}" 2>/dev/null)"
    [ "${owner}" = "${USER_NAME}" ] || continue
    for sub in "${d}"*/ ; do
      [ -d "${sub}" ] || continue
      sub_owner="$(stat -c '%U' "${sub}" 2>/dev/null)"
      [ "${sub_owner}" = "${USER_NAME}" ] || continue
      s="$(du -sh -- "${sub}" 2>/dev/null | cut -f1)"
      [ -n "${s}" ] && printf '    %-10s %s\n' "${s}" "${sub}"
    done
  done | sort -hr | head -25

  echo
done

# ---------------------------------------------------------------------------
# the verdict
# ---------------------------------------------------------------------------
echo "========================================================================"
echo " the verdict"
echo "========================================================================"
echo
for disk in "${DISKS[@]}"; do
  [ -d "${disk}" ] || continue
  free_bytes="$(df --output=avail -B1 "${disk}" 2>/dev/null | tail -n 1 | tr -d ' ')"
  [ -z "${free_bytes}" ] && continue
  free_gb=$((free_bytes / 1024 / 1024 / 1024))
  free_gb_100=$((free_bytes * 100 / 1024 / 1024 / 1024))

  echo "  ${disk}"
  if [ "${free_gb}" -lt 30 ]; then
    echo "      ${free_gb} GB free (${free_gb_100}%)  --  TOO TIGHT"
    echo "      the dataset alone is ~11 MB but the checkpoints and the conda"
    echo "      environment need tens of GB.  Do not put anything here."
  elif [ "${free_gb}" -lt 100 ]; then
    echo "      ${free_gb} GB free (${free_gb_100}%)  --  enough for the dataset"
    echo "      and the logs, but the model checkpoints may not fit."
    echo "      put the dataset and the logs here, the weights elsewhere."
  else
    echo "      ${free_gb} GB free (${free_gb_100}%)  --  usable"
  fi
  echo
done

echo "------------------------------------------------------------------------"
echo " how much the run needs"
echo "------------------------------------------------------------------------"
cat <<'TXT'
  the base model (7B, bf16)          ~15 GB   (one copy)
  the merged SFT model               ~15 GB   (one copy)
  the LoRA adapter                   ~0.1 GB
  the GRPO checkpoints (if kept)     ~15 GB each
  the dataset                        ~0.02 GB
  the conda environment + torch      ~15 GB
  the vLLM weights (a second copy)   ~15 GB

  So the comfortable minimum is ~60 GB on the disk that holds the weights,
  and it is better to have 150 GB.
TXT

echo
echo "Suggested layout:"
echo
echo "  export NL2MP_ROOT=<the disk with the most free space>"
echo "  mkdir -p \"\$NL2MP_ROOT\"/{data,runs,logs}"
echo "  ln -s \"\$NL2MP_ROOT\"/runs ~/runs    # so the scripts find them"
echo
