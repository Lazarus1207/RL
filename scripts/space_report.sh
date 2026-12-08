#!/usr/bin/env bash
# Report what the current user occupies on the large shared filesystems.
#
# Usage:  bash scripts/space_report.sh [mount_point ...]
#
# With no arguments it inspects every real filesystem.  With arguments it
# only inspects the given mount points, which is what you want when you are
# looking for room for the checkpoints:
#
#   bash scripts/space_report.sh /DATA/disk1 /DATA/disk2
#
# It prints, for each filesystem:
#   1. the filesystem and how much is free
#   2. the total size of the current user's home directory on that filesystem
#   3. the user's own directories, largest first
#   4. the users who occupy the filesystem the most (needs root)

set -u

hr() { printf '%s\n' "------------------------------------------------------------------------"; }

TARGETS=("$@")

# --------------------------------------------------------------------------
# 1. the filesystems
# --------------------------------------------------------------------------
echo "========================================================================"
echo " 1. the filesystems"
echo "========================================================================"
hr

df -h -x tmpfs -x devtmpfs -x squashfs 2>/dev/null || df -h

echo
echo "the writable ones, by the free space:"
df -h -x tmpfs -x devtmpfs -x squashfs 2>/dev/null \
  | awk 'NR>1 && $2 ~ /^\// {print $2, $4}' \
  | sort -k2 -hr

# --------------------------------------------------------------------------
# 2. the current user
# --------------------------------------------------------------------------
echo
echo "========================================================================"
echo " 2. the current user"
echo "========================================================================"
hr
echo "user:  $(id -un)  (uid=$(id -u))"
echo "home:  ${HOME}"
echo "groups: $(id -Gn | tr ' ' ',')"

if [ "${#TARGETS[@]}" -eq 0 ]; then
  TARGETS=(/DATA/disk1 /DATA/disk2 /DATA/disk0 /home)
fi

for mp in "${TARGETS[@]}"; do
  [ -d "${mp}" ] || { echo; echo "### ${mp}  (not present)"; continue; }

  echo
  echo "========================================================================"
  echo "  ${mp}"
  echo "========================================================================"
  hr

  free_h="$(df -h --output=avail "${mp}" 2>/dev/null | tail -n 1 | tr -d ' ')"
  size_h="$(df -h --output=size "${mp}" 2>/dev/null | tail -n 1 | tr -d ' ')"
  used_h="$(df -h --output=used "${mp}" 2>/dev/null | tail -n 1 | tr -d ' ')"
  echo "size: ${size_h}   used: ${used_h}   FREE: ${free_h}"

  # the user's own data on this filesystem
  echo
  echo "the user's own data on this filesystem:"
  if [ -w "${mp}" ] && [ "$(id -u)" -ne 0 ]; then
    find "${mp}" -maxdepth 3 -user "$(id -u)" -type d 2>/dev/null \
      | while read -r d; do
          s="$(du -sh -- "${d}" 2>/dev/null | cut -f1)"
          [ -n "${s}" ] && printf '  %-8s %s\n' "${s}" "${d}"
        done \
      | sort -hr | head -n 30
  else
    echo "  (need root to enumerate the directories owned by you)"
  fi

  # the top-level directories and who owns them
  echo
  echo "the top-level directories and their owners:"
  for d in "${mp}"/*/ ; do
    [ -d "${d}" ] || continue
    owner="$(stat -c '%U' "${d}" 2>/dev/null)"
    if [ "${owner}" = "$(id -un)" ]; then
      s="$(du -sh -- "${d}" 2>/dev/null | cut -f1)"
      printf '  %-8s %-14s %s\n' "${s}" "${owner}" "${d}"
    fi
  done 2>/dev/null | sort -hr | head -n 20

  echo
  echo "the top-level directories owned by somebody else (do not touch):"
  for d in "${mp}"/*/ ; do
    [ -d "${d}" ] || continue
    owner="$(stat -c '%U' "${d}" 2>/dev/null)"
    if [ "${owner}" != "$(id -un)" ]; then
      s="$(du -sh -- "${d}" 2>/dev/null | cut -f1)"
      printf '  %-8s %-14s %s\n' "${s}" "${owner}" "${d}"
    fi
  done 2>/dev/null | sort -hr | head -n 10
done

# --------------------------------------------------------------------------
# 3. the home directory
# --------------------------------------------------------------------------
echo
echo "========================================================================"
echo " 3. the home directory in detail"
echo "========================================================================"
hr
du -sh "${HOME}" 2>/dev/null || true
echo
du -sh -- "${HOME}"/* 2>/dev/null | sort -hr | head -n 20
echo
du -sh -- "${HOME}"/.[!.]* 2>/dev/null | sort -hr | head -n 15

# --------------------------------------------------------------------------
# 4. the inode usage
# --------------------------------------------------------------------------
echo
echo "========================================================================"
echo " 4. the inode usage"
echo "========================================================================"
hr
echo "a filesystem can be 'full' even when df shows free space, when the"
echo "inodes run out.  this happens on shared filesystems with many small files."
df -i -x tmpfs -x devtmpfs 2>/dev/null | head -n 15

echo
echo "========================================================================"
echo " 5. the quota, if one is set"
echo "========================================================================"
hr
if command -v quota >/dev/null 2>&1; then
  quota -s 2>/dev/null || echo "  (no quota information)"
elif command -v repquota >/dev/null 2>&1; then
  echo "  this is a shared filesystem; ask the administrator for the quota:"
  repquota -s 2>/dev/null | head -n 10 || true
else
  echo "  no quota tool on this machine"
fi

echo
echo "========================================================================"
echo " 6. the recommendation"
echo "========================================================================"
hr
echo "The checkpoints (runs/) need the most room.  Put them on the filesystem"
echo "with the most free space that you own."
echo
echo "  export NL2MP_ROOT=<that path>"
echo "  mkdir -p \"\${NL2MP_ROOT}\""
echo
echo "The dataset (data/dataset) and the conda environment need ~20 GB."
echo

