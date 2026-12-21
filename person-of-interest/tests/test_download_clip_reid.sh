#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Exercise both shell layers without Docker, downloads or model conversion.
set -euo pipefail
script="$(dirname "$0")/../scripts/download_clip_reid.sh"
fixture=$(mktemp -d)
trap 'rm -f "$fixture/log" "$fixture/repo/checkpoint.pth"; rmdir "$fixture/repo" "$fixture"' EXIT
mkdir "$fixture/repo"

docker() {
    if [[ $1 == volume ]]; then return 0; fi
    if [[ ${*: -3:1} == sh ]]; then
        if [[ $scenario == cached ]]; then echo yes; else echo no; fi
        return
    fi
    [[ ${*: -3:1} == bash && ${*: -2:1} == -c ]] || return 1
    local body=${*: -1}
    body=${body//\/tmp\/clip-reid/$fixture}
    body=${body//\/models\//$fixture/}
    bash -c "$body"
}
pip() { [[ $scenario != pip ]]; }
apt-get() { :; }
git() { :; }
mkdir() { :; }
ls() { :; }
gdown() {
    case $scenario in
        tls) echo 'SSL failure https://example.invalid/private' >&2; return 7 ;;
        missing) return 0 ;;
        empty) : > checkpoint.pth ;;
        *) printf 'fixture' > checkpoint.pth ;;
    esac
}
python3() {
    if [[ $2 == *torch.onnx.export* && $scenario == onnx ]]; then
        echo 'ONNX export exception' >&2
        return 8
    fi
}
ovc() {
    if [[ $scenario == conversion ]]; then
        echo 'OpenVINO conversion error' >&2
        return 9
    fi
}
export -f docker pip apt-get git mkdir ls gdown python3 ovc
export scenario fixture
check() {
    scenario=$1
    local rc=0
    bash "$script" >"$fixture/log" 2>&1 || rc=$?
    if [[ $rc != "$2" ]] || ! grep -Fq -- "$3" "$fixture/log" || grep -Fq -- "$4" "$fixture/log"; then
        echo "Unexpected result for $scenario (exit $rc)" >&2
        cat "$fixture/log" >&2
        exit 1
    fi
    echo "PASS $scenario"
}
check cached 0 'Skipping download' 'Installing dependencies'
check pip 1 'Installing dependencies' 'Downloading pretrained checkpoint'
check tls 7 'SSL failure [URL]' 'Exporting to ONNX'
check missing 1 'missing or empty' 'Exporting to ONNX'
check empty 1 'missing or empty' 'Exporting to ONNX'
check onnx 8 'ONNX export exception' 'Converting to OpenVINO'
check conversion 9 'OpenVINO conversion error' 'FP32 export complete'
check success 0 '=== Done ===' 'missing or empty'
