#!/bin/bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Initialize secrets, read zone_config.json, generate DLStreamer config,
# and generate .env for the full-stack deployment.
#
# Usage: ./scenescape/scripts/init.sh <app-dir>
# Example: ../scenescape/scripts/init.sh /path/to/suspicious-activity-detection

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCENESCAPE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_DIR="${1:-}"
# Accept resource config as $2 (positional arg) or RESOURCE_CONFIG env var.
# Positional arg takes precedence, but only if non-empty.
if [ -n "${2:-}" ]; then
    RESOURCE_CONFIG="$2"
fi

if [ -z "${APP_DIR}" ]; then
    echo "Usage: $0 <app-dir>"
    echo "  <app-dir> is the application directory containing configs/ and docker/"
    exit 1
fi

APP_DIR="$(cd "${APP_DIR}" && pwd)"
APP_NAME="$(basename "${APP_DIR}")"
SECRETS_DIR="${SCENESCAPE_DIR}/secrets"
ENV_FILE="${APP_DIR}/docker/.env"
APP_ENV_FILE="${APP_DIR}/.env"
SAMPLE_DATA_DIR="${SCENESCAPE_DIR}/sample_data"
# shellcheck source=zone-config.sh
. "${SCRIPT_DIR}/zone-config.sh"
resolve_zone_config "${APP_DIR}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

echo -e "${GREEN}=== Storewide Loss Prevention - Full Stack Init ===${NC}"
echo ""

# ---- Step 1: Generate Scenescape secrets ----
echo -e "${YELLOW}[1/4] Generating Scenescape secrets...${NC}"
SECRETS_GENERATED=0
if [ -f "${SECRETS_DIR}/django/secrets.py" ] && [ -f "${SECRETS_DIR}/certs/scenescape-ca.pem" ]; then
    echo "  Secrets already exist, skipping generation."
    echo "  (To regenerate: make clean-secrets && make run-scenescape)"
else
    chmod +x "${SECRETS_DIR}/generate_secrets.sh"
    bash "${SECRETS_DIR}/generate_secrets.sh"
    SECRETS_GENERATED=1
fi

# Ensure key files are readable inside Docker containers (fixes Permission denied
# on /run/secrets/certs/scenescape-web.key when the container user differs from
# the host user who generated the keys).
chmod 644 "${SECRETS_DIR}"/certs/*.key "${SECRETS_DIR}"/ca/*.key 2>/dev/null || true

# ---- Step 2: Read zone_config.json (single source of truth) ----
echo -e "${YELLOW}[2/4] Reading zone_config.json...${NC}"
if [ ! -f "${ZONE_CONFIG}" ]; then
    echo -e "${RED}ERROR: zone_config.json not found at ${ZONE_CONFIG}${NC}"
    if [ -d "${APP_DIR}/configs/usecase" ]; then
        echo "  Generate it with: make gen-zone-config USE_CASE=${USE_CASE:-retail}  (from ${APP_DIR})"
    fi
    exit 1
fi

# Extract all configuration from zone_config.json in one pass
eval "$(python3 -c "
import json, sys

cfg = json.load(open('${ZONE_CONFIG}'))

# Scene
print(f'SCENE_NAME=\"{cfg.get(\"scene_name\", \"\")}\"')
print(f'SCENE_ZIP=\"{cfg.get(\"scene_zip\", \"\")}\"')

# Cameras (new array format or legacy flat fields)
cameras = cfg.get('cameras', [])
if cameras:
    print(f'CAMERA_NAME=\"{cameras[0].get(\"name\", \"\")}\"')
    print(f'VIDEO_FILE=\"{cameras[0].get(\"video\", \"\")}\"')
    if len(cameras) > 1:
        print(f'CAMERA_NAME_2=\"{cameras[1].get(\"name\", \"\")}\"')
        print(f'VIDEO_FILE_2=\"{cameras[1].get(\"video\", \"\")}\"')
    else:
        print('CAMERA_NAME_2=\"\"')
        print('VIDEO_FILE_2=\"\"')
else:
    # Legacy flat fields
    print(f'CAMERA_NAME=\"{cfg.get(\"camera_name\", \"\")}\"')
    print(f'VIDEO_FILE=\"{cfg.get(\"video_file\", \"\")}\"')
    print(f'CAMERA_NAME_2=\"{cfg.get(\"camera_name_2\", \"\")}\"')
    print(f'VIDEO_FILE_2=\"{cfg.get(\"video_file_2\", \"\")}\"')

# Models
print(f'MODELS=\"{cfg.get(\"models\", \"\")}\"')
print(f'MODEL_PRECISION=\"{cfg.get(\"model_precision\", \"FP32\")}\"')

# Scenescape images
ss = cfg.get('scenescape', {})
print(f'SCENESCAPE_REGISTRY=\"{ss.get(\"registry\", \"\")}\"')
print(f'SCENESCAPE_VERSION=\"{ss.get(\"version\", \"latest\")}\"')
print(f'SCENESCAPE_CONTROLLER_IMAGE=\"{ss.get(\"controller_image\", \"intel/scenescape-controller\")}\"')
print(f'SCENESCAPE_MANAGER_IMAGE=\"{ss.get(\"manager_image\", \"intel/scenescape-manager\")}\"')
print(f'SCENESCAPE_ANALYTICS_IMAGE=\"{ss.get(\"analytics_image\", \"intel/scenescape-analytics\")}\"')
print(f'DLSTREAMER_VERSION=\"{ss.get(\"dlstreamer_version\", \"2026.1.0-20260331-weekly-ubuntu24\")}\"')
print(f'SCENESCAPE_API_USER=\"{ss.get(\"api_user\", \"admin\")}\"')

# Scenescape API
api = cfg.get('scenescape_api', {})
print(f'SCENESCAPE_API_URL=\"{api.get(\"base_url\", \"https://localhost\")}\"')

# Store
store = cfg.get('store', {})
print(f'STORE_NAME=\"{store.get(\"name\", \"Retail\")}\"')
print(f'STORE_ID=\"{store.get(\"id\", \"store_001\")}\"')

# Services
svc = cfg.get('services', {})
print(f'LP_SERVICE_PORT=\"{svc.get(\"lp_service_port\", 8082)}\"')
print(f'LOG_LEVEL=\"{svc.get(\"log_level\", \"INFO\")}\"')
print(f'SEAWEEDFS_S3_PORT=\"{svc.get(\"seaweedfs_s3_port\", 8333)}\"')
print(f'SEAWEEDFS_MASTER_PORT=\"{svc.get(\"seaweedfs_master_port\", 9333)}\"')
print(f'SEAWEEDFS_VOLUME_PORT=\"{svc.get(\"seaweedfs_volume_port\", 8080)}\"')

# Benchmark tuning knobs are no longer sourced from zone_config.json — they
# live directly in the app-level .env / .env.example (single source of truth).
# These prints only provide first-run seed defaults for docker/.env; see the
# app-level '.env' seeding block further below for the values actually used
# by 'make benchmark*'.
print(f'BENCHMARK_TARGET_LATENCY_MS=\"4000\"')
print(f'BENCHMARK_LATENCY_METRIC=\"avg\"')
print(f'BENCHMARK_SCENE_INCREMENT=\"1\"')
print(f'BENCHMARK_INIT_DURATION=\"45\"')
print(f'BENCHMARK_STABILISE_DURATION=\"30\"')
print(f'BENCHMARK_DURATION=\"120\"')
print(f'BENCHMARK_MAX_ITERATIONS=\"50\"')
print(f'BENCHMARK_MAX_ALERT_WAIT=\"180\"')
print(f'BENCHMARK_MIN_THROUGHPUT_RATIO=\"0.5\"')
print(f'RESULTS_PATH=\"./results\"')
" 2>/dev/null)"

# Apply defaults for required fields
SCENE_ZIP="${SCENE_ZIP:-storewide-loss-prevention.zip}"
VIDEO_FILE="${VIDEO_FILE:-lp-camera1.mp4}"
MODELS="${MODELS:-person-detection-retail-0013,person-reidentification-retail-0277}"

echo "  Scene name:  ${SCENE_NAME}"
echo "  Camera name: ${CAMERA_NAME}"
if [ -n "${CAMERA_NAME_2}" ]; then
    echo "  Camera name 2: ${CAMERA_NAME_2}"
fi
echo "  Scene zip:   ${SCENE_ZIP}"
echo "  Video file:  ${VIDEO_FILE}"
if [ -n "${VIDEO_FILE_2}" ]; then
    echo "  Video file 2: ${VIDEO_FILE_2}"
fi
echo "  Models:      ${MODELS}"

if [ -z "${SCENE_NAME}" ] || [ -z "${CAMERA_NAME}" ]; then
    echo -e "${RED}ERROR: zone_config.json must have scene_name and cameras[0].name${NC}"
    exit 1
fi

# Validate scene zip exists
SCENE_ZIP_PATH="${SCENESCAPE_DIR}/webserver/${SCENE_ZIP}"
if [ -n "${SCENE_ZIP}" ] && [ ! -f "${SCENE_ZIP_PATH}" ]; then
    echo -e "${YELLOW}WARNING: Scene zip not found at ${SCENE_ZIP_PATH}${NC}"
    echo "  Scene import will be skipped. Import manually via Scenescape UI."
fi

# Validate video exists
VIDEO_PATH="${SAMPLE_DATA_DIR}/${VIDEO_FILE}"
if [ ! -f "${VIDEO_PATH}" ]; then
    echo -e "${YELLOW}WARNING: Video not found at ${VIDEO_PATH}${NC}"
    echo "  Place your video file in scenescape/sample_data/"
fi

if [ -n "${VIDEO_FILE_2}" ]; then
    VIDEO_PATH_2="${SAMPLE_DATA_DIR}/${VIDEO_FILE_2}"
    if [ ! -f "${VIDEO_PATH_2}" ]; then
        echo -e "${YELLOW}WARNING: Video 2 not found at ${VIDEO_PATH_2}${NC}"
        echo "  Place your video file in scenescape/sample_data/"
    fi
fi

# ---- Step 3: Generate DLStreamer config.json (per camera) ----
echo -e "${YELLOW}[3/4] Generating DLStreamer pipeline configs...${NC}"

# SceneScape-specific configs may live under configs/scenescape/ (preferred) or
# directly under configs/ (legacy layout). Resolve each with that precedence.
if [ -f "${APP_DIR}/configs/scenescape/pipeline-config.json" ]; then
    DLSTREAMER_TEMPLATE="${APP_DIR}/configs/scenescape/pipeline-config.json"
else
    DLSTREAMER_TEMPLATE="${APP_DIR}/configs/pipeline-config.json"
fi
if [ ! -f "${DLSTREAMER_TEMPLATE}" ]; then
    echo -e "${RED}ERROR: DLStreamer template not found at ${DLSTREAMER_TEMPLATE}${NC}"
    exit 1
fi

# Resolve controller config paths (app-specific or Scenescape default)
if [ -f "${APP_DIR}/configs/scenescape/tracker-config.json" ]; then
    TRACKER_CONFIG="${APP_DIR}/configs/scenescape/tracker-config.json"
elif [ -f "${APP_DIR}/configs/tracker-config.json" ]; then
    TRACKER_CONFIG="${APP_DIR}/configs/tracker-config.json"
else
    echo -e "${YELLOW}WARNING: tracker-config.json not found in ${APP_DIR}/configs/scenescape/${NC}"
    echo "  Scenescape will use default from scenescape/controller/tracker-config.json"
    TRACKER_CONFIG="${SCENESCAPE_DIR}/controller/tracker-config.json"
fi
if [ -f "${APP_DIR}/configs/scenescape/reid-config.json" ]; then
    REID_CONFIG="${APP_DIR}/configs/scenescape/reid-config.json"
elif [ -f "${APP_DIR}/configs/reid-config.json" ]; then
    REID_CONFIG="${APP_DIR}/configs/reid-config.json"
else
    echo -e "${YELLOW}WARNING: reid-config.json not found in ${APP_DIR}/configs/scenescape/${NC}"
    echo "  Scenescape will use default from scenescape/controller/reid-config.json"
    REID_CONFIG="${SCENESCAPE_DIR}/controller/reid-config.json"
fi

DLSTREAMER_OUTPUT_DIR="${SCENESCAPE_DIR}/dlstreamer-pipeline-server"

# ---- Source AI-model settings from configs/.env.example (single source of truth) ----
ENV_EXAMPLE="${APP_DIR}/configs/.env.example"
AI_KEYS_REGEX='^(VLM_ENABLED|VLM_MODEL_NAME|VLM_PRECISION|TARGET_DEVICE|YOLO_MODEL_NAME|DETECT_MODEL|DETECT_MODEL_PRECISION|REID_MODEL|REID_MODEL_PRECISION|OVMS_IMAGE_TAG|MODEL_PRECISION|SCENESCAPE_REGISTRY|SCENESCAPE_VERSION|DLSTREAMER_VERSION|TZ)='
if [ -f "${ENV_EXAMPLE}" ]; then
    AI_ENV_TMP="$(mktemp)"
    grep -E "${AI_KEYS_REGEX}" "${ENV_EXAMPLE}" > "${AI_ENV_TMP}" || true
    set -a
    # shellcheck disable=SC1090
    . "${AI_ENV_TMP}"
    set +a
    rm -f "${AI_ENV_TMP}"
    echo "  Loaded AI-model settings from ${ENV_EXAMPLE}"
fi

# ---- Source VLM-recall / video-search settings from configs/.env.example ----
RECALL_KEYS_REGEX='^(RECALL_RTSP_BASE_URL|RECALL_BRIDGE_PORT|RECALL_UI_PORT|RECALL_SEGMENT_SECONDS|RECALL_MAX_UPLOAD_CLIPS)='
if [ -f "${ENV_EXAMPLE}" ]; then
    RECALL_ENV_TMP="$(mktemp)"
    grep -E "${RECALL_KEYS_REGEX}" "${ENV_EXAMPLE}" > "${RECALL_ENV_TMP}" || true
    set -a
    # shellcheck disable=SC1090
    . "${RECALL_ENV_TMP}"
    set +a
    rm -f "${RECALL_ENV_TMP}"
    echo "  Loaded VLM-recall settings from ${ENV_EXAMPLE}"
fi

# ---- Source SAD MCP settings from configs/.env.example ----
SAD_KEYS_REGEX='^(SAD_EVENT_HUB_URL|SAD_EVENT_DELIVERY|SAD_EVENT_HUB_MIN_SEVERITY|SAD_SEAWEEDFS_ALERTS_BUCKET|SAD_TIMEZONE|SAD_MQTT_INGEST_ENABLED)='
if [ -f "${ENV_EXAMPLE}" ]; then
    SAD_ENV_TMP="$(mktemp)"
    grep -E "${SAD_KEYS_REGEX}" "${ENV_EXAMPLE}" > "${SAD_ENV_TMP}" || true
    set -a
    # shellcheck disable=SC1090
    . "${SAD_ENV_TMP}"
    set +a
    rm -f "${SAD_ENV_TMP}"
    echo "  Loaded SAD MCP settings from ${ENV_EXAMPLE}"
fi

# Source device resource config (all-gpu-cpu.env, all-gpu.env, or all-cpu.env)
RESOURCE_CONFIG="${RESOURCE_CONFIG:-configs/res/all-gpu-cpu.env}"
RESOURCE_CONFIG_PATH="${APP_DIR}/${RESOURCE_CONFIG}"
if [ -f "${RESOURCE_CONFIG_PATH}" ]; then
    echo "  Loading resource config: ${RESOURCE_CONFIG}"
    set -a
    # shellcheck disable=SC1090
    . "${RESOURCE_CONFIG_PATH}"
    set +a
else
    echo -e "${RED}ERROR: Resource config not found at ${RESOURCE_CONFIG_PATH}${NC}"
    echo "Valid options: $(ls -1 "${APP_DIR}/configs/res/"*.env 2>/dev/null | xargs -I{} basename {} | tr '\n' ' ')"
    exit 1
fi

DETECT_DEVICE="${DETECT_DEVICE:-GPU}"
REID_DEVICE="${REID_DEVICE:-CPU}"
DETECT_MODEL="${DETECT_MODEL:-yolo11s}"
DETECT_MODEL_PRECISION="${DETECT_MODEL_PRECISION:-FP16}"
REID_MODEL="${REID_MODEL:-person-reidentification-retail-0277}"
REID_MODEL_PRECISION="${REID_MODEL_PRECISION:-FP16}"

# Auto-derive model-proc and labels: YOLO models need both, OpenVINO models skip labels
if [[ "${DETECT_MODEL}" == yolo* ]]; then
    DETECT_MODEL_PROC="${DETECT_MODEL_PROC:-yolo-v8.json}"
    DETECT_LABELS="labels-file=/home/pipeline-server/models/detect/${DETECT_MODEL}/labels.txt"
else
    DETECT_MODEL_PROC="${DETECT_MODEL_PROC:-${DETECT_MODEL}.json}"
    DETECT_LABELS=""
fi
MODEL_PRECISION="${MODEL_PRECISION:-FP32}"

echo "  Detect: ${DETECT_MODEL} (${DETECT_MODEL_PRECISION}) on ${DETECT_DEVICE}  ReID: ${REID_MODEL} (${REID_MODEL_PRECISION}) on ${REID_DEVICE}"

# Defaults for pipeline element variables (if not set by resource config)
DECODE="${DECODE:-rtph264depay ! h264parse ! vah264dec ! vapostproc ! video/x-raw(memory:VAMemory)}"
PRE_PROCESS="${PRE_PROCESS:-pre-process-backend=va-surface-sharing}"
PRE_PROCESS_CONFIG="${PRE_PROCESS_CONFIG:-}"
# FACE_PRE_PROCESS: pre-process backend for face-detection gvadetect.
# Face-detection runs after personreid which outputs system memory, so it must use
# opencv (not va-surface-sharing) even in GPU mode.
FACE_PRE_PROCESS="${FACE_PRE_PROCESS:-pre-process-backend=opencv}"
FACE_PRE_PROCESS_CONFIG="${FACE_PRE_PROCESS_CONFIG:-}"
DETECTION_OPTIONS="${DETECTION_OPTIONS:-ie-config=GPU_THROUGHPUT_STREAMS=2 nireq=2}"
REID_PRE_PROCESS="${REID_PRE_PROCESS:-pre-process-backend=opencv}"
REID_OPTIONS="${REID_OPTIONS:-nireq=2}"
POST_DETECT="${POST_DETECT:-}"
POST_INFERENCE="${POST_INFERENCE:-}"
QUEUE_OPTIONS="${QUEUE_OPTIONS:-max-size-buffers=1 leaky=downstream}"
DETECT_THRESHOLD="${DETECT_THRESHOLD:-0.5}"
INFERENCE_INTERVAL="${INFERENCE_INTERVAL:-3}"

echo "  Resource config: ${RESOURCE_CONFIG}"

# Build !-delimited element chains; insert leading " ! " only when non-empty
POST_DETECT_CHAIN=""
if [ -n "${POST_DETECT}" ]; then
    POST_DETECT_CHAIN="! ${POST_DETECT}"
fi
POST_INFERENCE_CHAIN=""
if [ -n "${POST_INFERENCE}" ]; then
    POST_INFERENCE_CHAIN="! ${POST_INFERENCE}"
fi

CLIP_REID_PRECISION="${CLIP_REID_PRECISION:-FP16}"
FACE_DETECTION_PRECISION="${FACE_DETECTION_PRECISION:-FP16}"

# Camera 1 — always generated
PIPELINE_CONFIG_1="${DLSTREAMER_OUTPUT_DIR}/${APP_NAME}-${CAMERA_NAME}-pipeline-config.json"
sed -e "s|{{CAMERA_NAME}}|${CAMERA_NAME}|g" \
    -e "s|{{DETECT_MODEL_PROC}}|${DETECT_MODEL_PROC}|g" \
    -e "s|{{DETECT_LABELS}}|${DETECT_LABELS}|g" \
    -e "s|{{DETECT_MODEL}}|${DETECT_MODEL}|g" \
    -e "s|{{DETECT_MODEL_PRECISION}}|${DETECT_MODEL_PRECISION}|g" \
    -e "s|{{DETECT_DEVICE}}|${DETECT_DEVICE}|g" \
    -e "s|{{REID_MODEL}}|${REID_MODEL}|g" \
    -e "s|{{REID_MODEL_PRECISION}}|${REID_MODEL_PRECISION}|g" \
    -e "s|{{REID_DEVICE}}|${REID_DEVICE}|g" \
    -e "s|{{MODEL_PRECISION}}|${MODEL_PRECISION}|g" \
    -e "s|{{CLIP_REID_PRECISION}}|${CLIP_REID_PRECISION}|g" \
    -e "s|{{FACE_DETECTION_PRECISION}}|${FACE_DETECTION_PRECISION}|g" \
    -e "s|{{DECODE}}|${DECODE}|g" \
    -e "s|{{PRE_PROCESS}}|${PRE_PROCESS}|g" \
    -e "s|{{PRE_PROCESS_CONFIG}}|${PRE_PROCESS_CONFIG}|g" \
    -e "s|{{FACE_PRE_PROCESS}}|${FACE_PRE_PROCESS}|g" \
    -e "s|{{FACE_PRE_PROCESS_CONFIG}}|${FACE_PRE_PROCESS_CONFIG}|g" \
    -e "s|{{DETECTION_OPTIONS}}|${DETECTION_OPTIONS}|g" \
    -e "s|{{REID_PRE_PROCESS}}|${REID_PRE_PROCESS}|g" \
    -e "s|{{REID_OPTIONS}}|${REID_OPTIONS}|g" \
    -e "s|{{POST_DETECT}}|${POST_DETECT_CHAIN}|g" \
    -e "s|{{POST_INFERENCE}}|${POST_INFERENCE_CHAIN}|g" \
    -e "s|{{QUEUE_OPTIONS}}|${QUEUE_OPTIONS}|g" \
    -e "s|{{DETECT_THRESHOLD}}|${DETECT_THRESHOLD}|g" \
    -e "s|{{INFERENCE_INTERVAL}}|${INFERENCE_INTERVAL}|g" \
    "${DLSTREAMER_TEMPLATE}" > "${PIPELINE_CONFIG_1}"
echo "  Camera 1: ${PIPELINE_CONFIG_1}"
echo "    Pipeline: reid_${CAMERA_NAME}  cameraid: ${CAMERA_NAME}"

# Camera 2 — generated only if defined in zone_config.json
PIPELINE_CONFIG_2=""
if [ -n "${CAMERA_NAME_2}" ]; then
    PIPELINE_CONFIG_2="${DLSTREAMER_OUTPUT_DIR}/${APP_NAME}-${CAMERA_NAME_2}-pipeline-config.json"
    sed -e "s|{{CAMERA_NAME}}|${CAMERA_NAME_2}|g" \
        -e "s|{{DETECT_MODEL_PROC}}|${DETECT_MODEL_PROC}|g" \
        -e "s|{{DETECT_LABELS}}|${DETECT_LABELS}|g" \
        -e "s|{{DETECT_MODEL}}|${DETECT_MODEL}|g" \
        -e "s|{{DETECT_MODEL_PRECISION}}|${DETECT_MODEL_PRECISION}|g" \
        -e "s|{{DETECT_DEVICE}}|${DETECT_DEVICE}|g" \
        -e "s|{{REID_MODEL}}|${REID_MODEL}|g" \
        -e "s|{{REID_MODEL_PRECISION}}|${REID_MODEL_PRECISION}|g" \
        -e "s|{{REID_DEVICE}}|${REID_DEVICE}|g" \
        -e "s|{{MODEL_PRECISION}}|${MODEL_PRECISION}|g" \
        -e "s|{{CLIP_REID_PRECISION}}|${CLIP_REID_PRECISION}|g" \
        -e "s|{{FACE_DETECTION_PRECISION}}|${FACE_DETECTION_PRECISION}|g" \
        -e "s|{{DECODE}}|${DECODE}|g" \
        -e "s|{{PRE_PROCESS}}|${PRE_PROCESS}|g" \
        -e "s|{{PRE_PROCESS_CONFIG}}|${PRE_PROCESS_CONFIG}|g" \
        -e "s|{{FACE_PRE_PROCESS}}|${FACE_PRE_PROCESS}|g" \
        -e "s|{{FACE_PRE_PROCESS_CONFIG}}|${FACE_PRE_PROCESS_CONFIG}|g" \
        -e "s|{{DETECTION_OPTIONS}}|${DETECTION_OPTIONS}|g" \
        -e "s|{{REID_PRE_PROCESS}}|${REID_PRE_PROCESS}|g" \
        -e "s|{{REID_OPTIONS}}|${REID_OPTIONS}|g" \
        -e "s|{{POST_DETECT}}|${POST_DETECT_CHAIN}|g" \
        -e "s|{{POST_INFERENCE}}|${POST_INFERENCE_CHAIN}|g" \
        -e "s|{{QUEUE_OPTIONS}}|${QUEUE_OPTIONS}|g" \
        -e "s|{{DETECT_THRESHOLD}}|${DETECT_THRESHOLD}|g" \
        -e "s|{{INFERENCE_INTERVAL}}|${INFERENCE_INTERVAL}|g" \
        "${DLSTREAMER_TEMPLATE}" > "${PIPELINE_CONFIG_2}"
    echo "  Camera 2: ${PIPELINE_CONFIG_2}"
    echo "    Pipeline: reid_${CAMERA_NAME_2}  cameraid: ${CAMERA_NAME_2}"
else
    # Fallback to camera 1 config so Docker Compose config resolution doesn't fail
    PIPELINE_CONFIG_2="${PIPELINE_CONFIG_1}"
    echo "  Camera 2: not configured (using camera 1 config as placeholder)"
fi

# ---- Step 4: Generate .env file ----
echo -e "${YELLOW}[4/4] Generating docker/.env...${NC}"

# Read generated secrets — honor SUPASS from environment if set
SUPASS="${SUPASS:-$(cat "${SECRETS_DIR}/supass" 2>/dev/null || echo "")}"
DBPASS=$(sed -nr "/DATABASE_PASSWORD=/s/.*'([^']+)'/\1/p" "${SECRETS_DIR}/django/secrets.py" 2>/dev/null || echo "")
CONTROLLER_AUTH=$(cat "${SECRETS_DIR}/controller.auth" 2>/dev/null || echo "")

USER_UID=$(id -u)
USER_GID=$(id -g)

# Preserve a previously-detected HOST_IP if the current shell doesn't export
# one, so re-running init.sh (e.g. via `make up`/`make demo` without HOST_IP
# exported) doesn't silently blank out WebRTC connectivity that was working
# before. HOST_IP is required for WebRTC ICE candidates in the Live Alerts UI.
if [ -z "${HOST_IP:-}" ] && [ -f "${ENV_FILE}" ]; then
    EXISTING_HOST_IP="$(grep -E '^HOST_IP=.+' "${ENV_FILE}" 2>/dev/null | cut -d= -f2-)"
    if [ -n "${EXISTING_HOST_IP}" ]; then
        HOST_IP="${EXISTING_HOST_IP}"
        echo -e "${YELLOW}  HOST_IP not set in environment — reusing previously configured value: ${HOST_IP}${NC}"
    fi
fi

# If secrets were freshly generated, remove stale DB volumes so PostgreSQL
# reinitializes with the new password.  Only remove volumes belonging to the
# storewide-lp compose project (set in scenescape/docker-compose.yaml).
if [ "${SECRETS_GENERATED}" = "1" ]; then
    echo "  New secrets generated — removing stale DB volumes..."
    for vol in storewide-lp_vol-db storewide-lp_vol-migrations; do
        docker volume rm "$vol" 2>/dev/null && echo "    Removed $vol" || true
    done
fi

mkdir -p "$(dirname "${ENV_FILE}")"

if [ -f "${ENV_FILE}" ]; then
    echo "  ${ENV_FILE} already exists. Backing up to ${ENV_FILE}.bak"
    cp "${ENV_FILE}" "${ENV_FILE}.bak"
fi

cat > "${ENV_FILE}" <<EOF
# Auto-generated by init.sh from ${ZONE_CONFIG}
# Regenerate: make init  (or ../scenescape/scripts/init.sh ${APP_DIR})
# Generated: $(date -Iseconds)

# ---- Secrets (auto-generated) ----
SECRETSDIR=${SECRETS_DIR}
SUPASS=${SUPASS}
DATABASE_PASSWORD=${DBPASS}
CONTROLLER_AUTH=${CONTROLLER_AUTH}
UID=${USER_UID}
GID=${USER_GID}

# ---- Scene (from zone_config.json) ----
SCENE_NAME=${SCENE_NAME}
CAMERA_NAME=${CAMERA_NAME}
CAMERA_NAME_2=${CAMERA_NAME_2}
SCENE_ZIP=${SCENE_ZIP}
VIDEO_FILE=${VIDEO_FILE}
VIDEO_FILE_2=${VIDEO_FILE_2}

# ---- DLStreamer pipeline config (generated per camera) ----
PIPELINE_CONFIG=${PIPELINE_CONFIG_1}
PIPELINE_CONFIG_2=${PIPELINE_CONFIG_2}

# ---- Controller configs (from app configs/) ----
TRACKER_CONFIG=${TRACKER_CONFIG}
REID_CONFIG=${REID_CONFIG}

# ---- OpenVINO Models (from zone_config.json) ----
MODELS=${MODELS}
MODEL_PRECISION=${MODEL_PRECISION}

# ---- Scenescape images (from zone_config.json) ----
SCENESCAPE_REGISTRY=${SCENESCAPE_REGISTRY}
SCENESCAPE_VERSION=${SCENESCAPE_VERSION}
SCENESCAPE_CONTROLLER_IMAGE=${SCENESCAPE_CONTROLLER_IMAGE}
SCENESCAPE_MANAGER_IMAGE=${SCENESCAPE_MANAGER_IMAGE}
SCENESCAPE_ANALYTICS_IMAGE=${SCENESCAPE_ANALYTICS_IMAGE}
DLSTREAMER_VERSION=${DLSTREAMER_VERSION}

# ---- Store (from zone_config.json) ----
STORE_NAME=${STORE_NAME}
STORE_ID=${STORE_ID}

# ---- Services (from zone_config.json) ----
LP_SERVICE_PORT=${LP_SERVICE_PORT}
LOG_LEVEL=${LOG_LEVEL}
TZ=${TZ:-UTC}

# ---- SeaweedFS (from zone_config.json) ----
SEAWEEDFS_S3_PORT=${SEAWEEDFS_S3_PORT}
SEAWEEDFS_MASTER_PORT=${SEAWEEDFS_MASTER_PORT}
SEAWEEDFS_VOLUME_PORT=${SEAWEEDFS_VOLUME_PORT}

# ---- Scenescape API (from zone_config.json scenescape_api.base_url) ----
SCENESCAPE_API_URL=${SCENESCAPE_API_URL}
SCENESCAPE_API_USER=${SCENESCAPE_API_USER}
SCENESCAPE_API_PASSWORD=${SUPASS}

# ---- Benchmark (from zone_config.json "benchmark" block) ----
# To change these values, edit the selected scenario config -- NOT this file.
# This section is regenerated from zone_config.json on every 'make init' /
# 'make benchmark*' run, so manual edits here will be silently overwritten.
BENCHMARK_TARGET_LATENCY_MS=${BENCHMARK_TARGET_LATENCY_MS}
BENCHMARK_LATENCY_METRIC=${BENCHMARK_LATENCY_METRIC}
BENCHMARK_SCENE_INCREMENT=${BENCHMARK_SCENE_INCREMENT}
BENCHMARK_INIT_DURATION=${BENCHMARK_INIT_DURATION}
BENCHMARK_STABILISE_DURATION=${BENCHMARK_STABILISE_DURATION}
BENCHMARK_DURATION=${BENCHMARK_DURATION}
BENCHMARK_MAX_ITERATIONS=${BENCHMARK_MAX_ITERATIONS}
BENCHMARK_MAX_ALERT_WAIT=${BENCHMARK_MAX_ALERT_WAIT}
BENCHMARK_MIN_THROUGHPUT_RATIO=${BENCHMARK_MIN_THROUGHPUT_RATIO}
RESULTS_PATH=${RESULTS_PATH}

# ---- AI Models (sourced from configs/.env.example) ----
VLM_ENABLED=${VLM_ENABLED:-true}
VLM_MODEL_NAME=${VLM_MODEL_NAME:-Qwen/Qwen2.5-VL-7B-Instruct}
VLM_PRECISION=${VLM_PRECISION:-int8}
TARGET_DEVICE=${TARGET_DEVICE:-GPU}
YOLO_MODEL_NAME=${YOLO_MODEL_NAME:-yolo26n-pose}
DETECT_MODEL=${DETECT_MODEL}
DETECT_MODEL_PRECISION=${DETECT_MODEL_PRECISION}
REID_MODEL=${REID_MODEL}
REID_MODEL_PRECISION=${REID_MODEL_PRECISION}
OVMS_IMAGE_TAG=${OVMS_IMAGE_TAG:-2026.1-gpu}

# ---- Device Resource Config (ITEP-92805: persisted so make up auto-applies NPU overlay) ----
RESOURCE_CONFIG=${RESOURCE_CONFIG}
DECODE=${DECODE}
DETECT_DEVICE=${DETECT_DEVICE}
REID_DEVICE=${REID_DEVICE}
PRE_PROCESS=${PRE_PROCESS}
DETECTION_OPTIONS=${DETECTION_OPTIONS}
REID_PRE_PROCESS=${REID_PRE_PROCESS}
REID_OPTIONS=${REID_OPTIONS}
POST_DETECT=${POST_DETECT}
POST_INFERENCE=${POST_INFERENCE}
QUEUE_OPTIONS=${QUEUE_OPTIONS}
DETECT_THRESHOLD=${DETECT_THRESHOLD}
INFERENCE_INTERVAL=${INFERENCE_INTERVAL}

# ---- WebRTC / MediaMTX ----
HOST_IP=${HOST_IP}

# ---- VLM Recall Bridge / Video Search (from configs/.env.example) ----
RECALL_RTSP_BASE_URL=${RECALL_RTSP_BASE_URL:-rtsp://mediaserver:8554}
RECALL_BRIDGE_PORT=${RECALL_BRIDGE_PORT:-8090}
RECALL_UI_PORT=${RECALL_UI_PORT:-7861}
RECALL_SEGMENT_SECONDS=${RECALL_SEGMENT_SECONDS:-60}
RECALL_MAX_UPLOAD_CLIPS=${RECALL_MAX_UPLOAD_CLIPS:-0}

# ---- SAD MCP service (from configs/.env.example) ----
SAD_EVENT_HUB_URL=${SAD_EVENT_HUB_URL:-}
SAD_EVENT_DELIVERY=${SAD_EVENT_DELIVERY:-on}
SAD_EVENT_HUB_MIN_SEVERITY=${SAD_EVENT_HUB_MIN_SEVERITY:-critical}
SAD_SEAWEEDFS_ALERTS_BUCKET=${SAD_SEAWEEDFS_ALERTS_BUCKET:-alerts}
SAD_TIMEZONE=${SAD_TIMEZONE:-Asia/Kolkata}
SAD_MQTT_INGEST_ENABLED=${SAD_MQTT_INGEST_ENABLED:-true}

# ---- Host user identity (for Docker bind-mount file ownership) ----
HOST_UID=$(id -u)
HOST_GID=$(id -g)
EOF

# Opt-in: only stream-density benchmarks pass this; normal init leaves scene-import at its default of 1.
if [ -n "${STREAM_DENSITY:-}" ]; then
    if ! [[ "${STREAM_DENSITY}" =~ ^[1-9][0-9]*$ ]]; then
        echo -e "${RED}ERROR: STREAM_DENSITY must be a positive integer, got '${STREAM_DENSITY}'${NC}"
        exit 1
    fi
    echo "STREAM_DENSITY=${STREAM_DENSITY}" >> "${ENV_FILE}"
    echo "  Stream density: ${STREAM_DENSITY}"
fi

# Seed benchmark knobs into the app-level .env for POI only, on first run.
# Unlike the rest of this script, this is a SEED-IF-MISSING operation, not a
# sync: the app .env is the single, persistent source of truth for benchmark
# tuning (target latency, durations, etc.) once it exists. Re-running `make
# init` must never silently stomp values the user has edited in .env.
if [ "${APP_NAME}" = "person-of-interest" ]; then
    mkdir -p "$(dirname "${APP_ENV_FILE}")"
    touch "${APP_ENV_FILE}"

    seed_env_var_if_missing() {
        local file="$1"
        local key="$2"
        local value="$3"
        if ! grep -qE "^${key}=" "${file}"; then
            printf "%s=%s\n" "${key}" "${value}" >> "${file}"
        fi
    }

    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_TARGET_LATENCY_MS" "${BENCHMARK_TARGET_LATENCY_MS}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_LATENCY_METRIC" "${BENCHMARK_LATENCY_METRIC}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_SCENE_INCREMENT" "${BENCHMARK_SCENE_INCREMENT}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_INIT_DURATION" "${BENCHMARK_INIT_DURATION}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_STABILISE_DURATION" "${BENCHMARK_STABILISE_DURATION}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_DURATION" "${BENCHMARK_DURATION}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_MAX_ITERATIONS" "${BENCHMARK_MAX_ITERATIONS}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_MAX_ALERT_WAIT" "${BENCHMARK_MAX_ALERT_WAIT}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "BENCHMARK_MIN_THROUGHPUT_RATIO" "${BENCHMARK_MIN_THROUGHPUT_RATIO}"
    seed_env_var_if_missing "${APP_ENV_FILE}" "RESULTS_PATH" "${RESULTS_PATH}"
fi

echo ""
echo -e "${GREEN}=== Init complete ===${NC}"
echo ""
echo "Generated files:"
echo "  Secrets:              ${SECRETS_DIR}/"
echo "  Pipeline config (1):  ${PIPELINE_CONFIG_1}"
if [ -n "${PIPELINE_CONFIG_2}" ]; then
echo "  Pipeline config (2):  ${PIPELINE_CONFIG_2}"
fi
echo "  Tracker config:       ${TRACKER_CONFIG}"
echo "  Reid config:          ${REID_CONFIG}"
echo "  Env:                  ${ENV_FILE}"
echo ""
echo "All values sourced from: ${ZONE_CONFIG}"
echo ""
echo "Scene: ${SCENE_NAME}"
echo "  Camera: ${CAMERA_NAME}  Video: ${VIDEO_FILE}  Zip: ${SCENE_ZIP}"
echo -e "  SUPASS: ${YELLOW}${SUPASS}${NC}"
echo ""
echo "To change any setting: edit configs/zone_config.json, then re-run init.sh"
echo ""
echo "Next steps:"
echo "  1. Place your video in scenescape/sample_data/${VIDEO_FILE}"
echo "  2. Place your scene zip in scenescape/webserver/${SCENE_ZIP}"
echo "  3. Start from your app directory:"
echo "       make run-scenescape   (Scenescape only)"
echo "       make demo             (full stack)"
echo ""
echo "  4. Open Scenescape UI:  https://localhost"
echo "     Login: admin / ${SUPASS}"
