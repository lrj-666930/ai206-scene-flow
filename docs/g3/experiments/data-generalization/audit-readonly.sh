#!/usr/bin/env bash
# Run inside the new AutoDL Linux terminal after confirming disk-copy completion.
set -u
hostname
date -Is
nvidia-smi
df -h /root/autodl-tmp
findmnt /root/autodl-tmp
if command -v conda >/dev/null; then conda env list; fi
for directory in /root/autodl-tmp /root/autodl-fs /root/miniconda3/envs; do
    if test -d "$directory"; then
        find "$directory" -maxdepth 4 -type d \( -name .git -o -iname '*fastnsf*' -o -iname '*g3*' -o -name envs \) -print
    fi
done
find /root/autodl-tmp -maxdepth 5 -type d -name .git -print0 | while IFS= read -r -d '' metadata; do
    project=$(dirname "$metadata")
    printf '\nProject %s\n' "$project"
    git -C "$project" status --short --branch
    git -C "$project" branch
    git -C "$project" log -5 --oneline
    # Omit credential-bearing remote URLs.
    git -C "$project" remote -v | sed -E 's#(https?://)[^/@ ]+:[^/@ ]+@#\1[redacted]@#g'
done
du -h --max-depth=2 /root/autodl-tmp 2>/dev/null
find /root/autodl-tmp -maxdepth 6 -type f \( -name training_traces.zip -o -name feature_schema.json -o -name '*manifest*.csv' -o -name '*.ckpt' -o -name '*.pkl' \) -printf '%s %p\n'
