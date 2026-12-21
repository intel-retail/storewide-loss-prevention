#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
cleanup() {
    rm -f -- "$tmp/0022/swlp/previous.txt" "$tmp/linked/swlp" "$tmp/error" "$tmp/env"
    find "$tmp" -depth -type d -empty -delete
}
trap cleanup EXIT

for mask in 0002 0022; do
    results="$tmp/$mask"
    (umask "$mask"; make -s prepare-results RESULTS_PATH="$results")
    [[ $(stat -c %a "$results/swlp") == 775 ]]
    [[ $(stat -c %a "$results/ba") == "$(stat -c %a "$results")" ]]
done

results="$tmp/0022"
chmod 755 "$results/swlp"
touch "$results/swlp/previous.txt"
make -s prepare-results RESULTS_PATH="$results"
[[ $(stat -c %a "$results/swlp") == 775 && -f "$results/swlp/previous.txt" ]]

mkdir -m 700 "$tmp/private"
mkdir "$tmp/linked"
ln -s "$tmp/private" "$tmp/linked/swlp"
if make -s prepare-results RESULTS_PATH="$tmp/linked" 2>"$tmp/error"; then
    echo "Unexpectedly accepted a symlink" >&2
    exit 1
fi
[[ $(stat -c %a "$tmp/private") == 700 ]]

unset HOST_GID
export TAG=test SECRETSDIR="$tmp/secrets" DATABASE_PASSWORD=unused SUPASS=unused
for gid in 1001 1000; do
    printf 'HOST_GID=%s\n' "$gid" > "$tmp/env"
    docker compose --project-directory . --env-file "$tmp/env" \
        -f ../scenescape/docker-compose.yaml -f docker/docker-compose.yaml \
        config --format json |
        jq -e --arg gid "$gid" '.services["scene-understanding-service"] |
            .group_add == [$gid] and .user == null' >/dev/null
done
echo "SAD results permissions and Compose configuration: PASS"
