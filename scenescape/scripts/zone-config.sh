#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Sourced by the SceneScape scripts so they all read the same zone_config.json.
# Must stay in sync with _zone_config_path() in performance-tools swlp_stream_density.py.

# Sets ZONE_CONFIG for <app-dir>. An explicit ZONE_CONFIG wins (relative paths are
# relative to <app-dir>). Apps with configs/usecase/ use the selected USE_CASE and
# never fall back to the legacy configs/zone_config.json.
resolve_zone_config() {
    local app_dir="$1"
    if [ -n "${ZONE_CONFIG:-}" ]; then
        case "${ZONE_CONFIG}" in
            /*) ;;
            *) ZONE_CONFIG="${app_dir}/${ZONE_CONFIG}" ;;
        esac
    elif [ -d "${app_dir}/configs/usecase" ]; then
        local use_case
        use_case="$(echo "${USE_CASE:-retail}" | tr '[:upper:]' '[:lower:]')"
        ZONE_CONFIG="${app_dir}/configs/usecase/${use_case}/zone_config.json"
    else
        ZONE_CONFIG="${app_dir}/configs/zone_config.json"
    fi
}
