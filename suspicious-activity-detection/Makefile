# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Storewide Loss Prevention - Makefile
#
# Full-stack deployment using pre-built Scenescape Docker images.
# No Scenescape source checkout required.
# Scenescape-specific targets are in scenescape/Makefile.

TAG ?= latest
REGISTRY ?= true

SCENESCAPE_DIR := ../scenescape
COMPOSE_SCENESCAPE := docker compose --project-directory . --env-file docker/.env -f $(SCENESCAPE_DIR)/docker-compose.yaml
COMPOSE_LP := docker compose --project-directory . --env-file docker/.env -f docker/docker-compose.yaml
COMPOSE_ALL := docker compose --project-directory . --env-file docker/.env -f $(SCENESCAPE_DIR)/docker-compose.yaml -f docker/docker-compose.yaml

# Device resource config: pass DEVICE=all-gpu-cpu.env, all-gpu.env, all-cpu.env, or all-npu-cpu.env.
# Default to the portable GPU detect + CPU re-identification profile; NPU profiles
# add their device mapping through docker-compose.npu.yaml below.
DEVICE ?= all-gpu-cpu.env
RESOURCE_CONFIG := configs/res/$(DEVICE)
NPU_OVERRIDE := docker/docker-compose.npu.yaml
# A profile "uses" the NPU when detection or re-identification targets NPU.
# Tolerate surrounding whitespace / trailing CR (CRLF-edited env files) so a
# real NPU profile is never silently missed.
USES_NPU := $(shell grep -Eq '^(DETECT_DEVICE|REID_DEVICE)[[:space:]]*=[[:space:]]*NPU[[:space:]]*$$' $(RESOURCE_CONFIG) 2>/dev/null && echo true || echo false)
# The real NPU device node is /dev/accel/accel0 (/dev/accel itself is a
# directory, so it can exist without a working NPU).
NPU_PRESENT := $(shell ls /dev/accel/accel* >/dev/null 2>&1 && echo true || echo false)
ifeq ($(USES_NPU),true)
	COMPOSE_ALL := $(COMPOSE_ALL) -f $(NPU_OVERRIDE)
endif

# When stream-density override exists, layer it in
CAMERAS_OVERRIDE := docker/docker-compose.cameras.yaml
COMPOSE_ALL := $(if $(wildcard $(CAMERAS_OVERRIDE)),$(COMPOSE_ALL) -f $(CAMERAS_OVERRIDE),$(COMPOSE_ALL))

# Enable Gradio UI (set to false to skip)
ENABLE_UI ?= true

# Select exactly one application scenario at runtime.
# Valid values: retail, kitchen.
USE_CASE ?= retail
USE_CASE_LOWER := $(shell echo $(USE_CASE) | tr A-Z a-z)
USECASE_DIR := configs/usecase/$(USE_CASE_LOWER)
USECASE_SCENE_CONFIG := $(USECASE_DIR)/scene-config.yaml
USECASE_RULES_CONFIG := $(USECASE_DIR)/rules.yaml
USECASE_PATTERNS_CONFIG := $(USECASE_DIR)/patterns.yaml
USECASE_ALERT_CONFIG := $(USECASE_DIR)/alert-config.yaml
USECASE_ZONE_CONFIG := $(USECASE_DIR)/zone_config.json
export USE_CASE := $(USE_CASE_LOWER)

# Conditionally enable the Gradio UI profile
ENABLE_UI_LOWER := $(shell echo $(ENABLE_UI) | tr A-Z a-z)
ifeq ($(ENABLE_UI_LOWER),true)
  COMPOSE_ALL := $(COMPOSE_ALL) --profile ui
endif

# ---- Stack mode -------------------------------------------------------------
# MODE selects what `make up` / `make down` operate on:
#   core   (default) — SceneScape + Suspicious Activity only (no search)
#   full             — core + the search/recall stack
#   search           — only the standalone search/recall stack
#
# Legacy aliases still work (and map onto MODE):
#   ENABLE_SEARCH=true  =>  MODE=full
#   SEARCH_ONLY=true    =>  MODE=search
MODE ?= core
MODE_LOWER := $(shell echo $(MODE) | tr A-Z a-z)

ENABLE_SEARCH ?= false
ENABLE_SEARCH_LOWER := $(shell echo $(ENABLE_SEARCH) | tr A-Z a-z)
SEARCH_ONLY ?= false
SEARCH_ONLY_LOWER := $(shell echo $(SEARCH_ONLY) | tr A-Z a-z)

# MODE is the primary selector; map it onto the underlying control flags that
# the up/down targets already use.
ifeq ($(MODE_LOWER),full)
  ENABLE_SEARCH_LOWER := true
endif
ifeq ($(MODE_LOWER),search)
  SEARCH_ONLY_LOWER := true
endif

# Recall UI button/page: shown whenever the search stack runs (full or search).
ifeq ($(ENABLE_SEARCH_LOWER),true)
  export ENABLE_RECALL := true
else ifeq ($(SEARCH_ONLY_LOWER),true)
  export ENABLE_RECALL := true
else
  export ENABLE_RECALL := false
endif

RESULTS_PATH ?= ./results

export TAG
REGISTRY_URL = intel/

# Normalize REGISTRY to lowercase for case-insensitive comparison
REGISTRY_LOWER := $(shell echo $(REGISTRY) | tr A-Z a-z)

# Auto-shutdown timeout in minutes (0 = disabled)
AUTO_STOP_MINUTES ?= 0

# Validate DEVICE before doing anything
.PHONY: validate-device
validate-device:
	@if [ ! -f "$(RESOURCE_CONFIG)" ]; then \
		echo "\033[1;31mERROR: Invalid DEVICE='$(DEVICE)'. File '$(RESOURCE_CONFIG)' not found.\033[0m"; \
		echo "Valid options:"; \
		ls -1 configs/res/*.env 2>/dev/null | xargs -I{} basename {} | sed 's/^/  - /'; \
		exit 1; \
	fi
	@if [ "$(USES_NPU)" = "true" ] && [ "$(NPU_PRESENT)" != "true" ]; then \
		echo "\033[1;31mERROR: DEVICE='$(DEVICE)' requires an Intel NPU, but no NPU device node (/dev/accel/accel0) was found on this host.\033[0m"; \
		echo "Use a non-NPU profile, for example: make up DEVICE=all-gpu-cpu.env"; \
		echo "For CPU-only systems, use: make up DEVICE=all-cpu.env"; \
		exit 1; \
	fi

.PHONY: validate-use-case
validate-use-case:
	@if [ "$(USE_CASE_LOWER)" != "retail" ] && [ "$(USE_CASE_LOWER)" != "kitchen" ]; then \
		echo "\033[1;31mERROR: Invalid USE_CASE='$(USE_CASE)'. Use one of: retail, kitchen.\033[0m"; \
		exit 1; \
	fi
	@if [ ! -d "$(USECASE_DIR)" ]; then \
		echo "\033[1;31mERROR: Missing use case config directory: $(USECASE_DIR).\033[0m"; \
		exit 1; \
	fi
	@for f in scene-config.yaml rules.yaml patterns.yaml alert-config.yaml; do \
		if [ ! -f "$(USECASE_DIR)/$$f" ]; then \
			echo "\033[1;31mERROR: Missing use case config: $(USECASE_DIR)/$$f.\033[0m"; \
			exit 1; \
		fi; \
	done

.PHONY: select-use-case
select-use-case: validate-use-case
	@echo "  ✓ selected USE_CASE=$(USE_CASE_LOWER) from $(USECASE_DIR)"


# ---- Submodules ----

.PHONY: update-submodules
update-submodules:
	@echo "Updating submodules: edge-ai-libraries and performance-tools"
	cd .. && git submodule sync -- edge-ai-libraries performance-tools
	cd .. && git submodule update --init --remote edge-ai-libraries performance-tools
	cd ../edge-ai-libraries && git sparse-checkout init --cone
	cd ../edge-ai-libraries && git sparse-checkout set microservices/scene-understanding-service microservices/behavioral-analysis
	@echo "Submodules updated. edge-ai-libraries sparse checkout ready."

# ---- Models ----

.PHONY: download-models
download-models:
	@echo "Downloading models for Suspicious Activity Detection..."
	bash download_models/model_download.sh

.PHONY: download-sample-data
download-sample-data: gen-zone-config
	@echo "Downloading sample video..."
	ZONE_CONFIG="$(abspath $(USECASE_ZONE_CONFIG))" bash download_models/download_sample_video.sh


# ---- Initialization ----

# Generate the legacy zone_config.json that the vendored SceneScape scripts
# consume, from the selected scenario's scene-config.yaml.
.PHONY: gen-zone-config
gen-zone-config: validate-use-case
	@SCENE_CONFIG="$(USECASE_SCENE_CONFIG)" ZONE_CONFIG="$(USECASE_ZONE_CONFIG)" python3 scripts/gen-zone-config.py

.PHONY: init
init: gen-zone-config
	@ZONE_CONFIG="$(abspath $(USECASE_ZONE_CONFIG))" $(MAKE) -C $(SCENESCAPE_DIR) APP_DIR=$(CURDIR) RESOURCE_CONFIG=$(RESOURCE_CONFIG) init

# ---- Full Stack (Scenescape + LP) ----

.PHONY: prepare-results
prepare-results:
	@mkdir -p -- "$(RESULTS_PATH)/ba" "$(RESULTS_PATH)/swlp"
	@dir="$(RESULTS_PATH)/swlp"; \
	if [ -L "$$dir" ] || [ "$$(stat -c '%u:%g' -- "$$dir")" != "$$(id -u):$$(id -g)" ]; then \
		echo "Expected $$dir to be a directory owned by the current user and primary group" >&2; exit 1; \
	fi; \
	chmod g+rwx -- "$$dir"

.PHONY: up

ifeq ($(SEARCH_ONLY_LOWER),true)
# SEARCH_ONLY=true → run only the standalone search/recall stack (no SceneScape,
# no LP services). Delegates to `run-search`.
up:
	@echo "=== SEARCH_ONLY=true → starting standalone search stack only (SceneScape + LP skipped) ==="
	@$(MAKE) run-search
else
up: validate-device download-sample-data prepare-results
	@ZONE_CONFIG="$(abspath $(USECASE_ZONE_CONFIG))" $(MAKE) -C $(SCENESCAPE_DIR) APP_DIR=$(CURDIR) RESOURCE_CONFIG=$(RESOURCE_CONFIG) init init-sample-data download-models init-volumes
	@$(MAKE) patch-device
	@if [ "$(REGISTRY)" = "true" ]; then \
		echo "Pulling LP images from $(REGISTRY_URL)..."; \
		DOCKER_REGISTRY=$(REGISTRY_URL) $(COMPOSE_ALL) pull; \
	else \
		echo "Building LP images..."; \
		BUILD_SERVICES="scene-understanding-service behavioral-analysis sad-mcp-service"; \
		if [ "$(ENABLE_UI_LOWER)" = "true" ]; then \
			BUILD_SERVICES="$$BUILD_SERVICES swlp-suspicious-ui"; \
		fi; \
		$(COMPOSE_ALL) build $$BUILD_SERVICES; \
	fi
	@if [ "$(ENABLE_SEARCH_LOWER)" = "true" ]; then \
		if [ "$(REGISTRY)" = "true" ]; then \
			echo "Pulling recall bridge image from $(REGISTRY_URL)..."; \
			DOCKER_REGISTRY=$(REGISTRY_URL) $(SEARCH_ENV) $(COMPOSE_FULL) pull vss-recall-bridge; \
		else \
			echo "Building recall bridge image..."; \
			$(SEARCH_ENV) $(COMPOSE_FULL) build vss-recall-bridge; \
		fi; \
	fi
	@echo ""
	@echo "=== Starting all services (single docker compose) ==="
	@if [ "$(ENABLE_SEARCH_LOWER)" = "true" ]; then \
		echo "Starting pgserver first and ensuring 'video_summary_db' exists (before pipeline-manager)..."; \
		$(SEARCH_ENV) $(COMPOSE_FULL) up -d pgserver; \
		PG=$$(docker ps --filter name=pgserver --format '{{.Names}}' | head -n1); \
		if [ -n "$$PG" ]; then \
			for i in $$(seq 1 30); do \
				docker exec "$$PG" pg_isready -U scenescape -d scenescape >/dev/null 2>&1 && break; \
				sleep 2; \
			done; \
			docker exec "$$PG" psql -U scenescape -tc "SELECT 1 FROM pg_database WHERE datname='video_summary_db'" 2>/dev/null | grep -q 1 \
				|| docker exec "$$PG" createdb -U scenescape video_summary_db 2>/dev/null \
				&& echo "  ✓ database video_summary_db ready on $$PG" \
				|| echo "  ✓ database video_summary_db already present"; \
		else \
			echo "  ! pgserver container not found — pipeline-manager may need a manual createdb"; \
		fi; \
		$(SEARCH_ENV) $(COMPOSE_FULL) up -d; \
		echo "Ensuring recall bridge is running..."; \
		$(SEARCH_ENV) $(COMPOSE_FULL) up -d vss-recall-bridge 2>/dev/null || true; \
		echo "Connecting recall bridge to the LP network for the unified UI..."; \
		BRIDGE=$$(docker ps --filter name=vss-recall-bridge --format '{{.Names}}' | head -n1); \
		if [ -n "$$BRIDGE" ]; then \
			docker network connect --alias vss-recall-bridge $(LP_NETWORK) "$$BRIDGE" 2>/dev/null \
				&& echo "  ✓ $$BRIDGE attached to $(LP_NETWORK)" \
				|| echo "  ✓ $$BRIDGE already on $(LP_NETWORK)"; \
		fi; \
	else \
		$(COMPOSE_ALL) up -d; \
	fi

	@echo ""
	@echo "Services running:"
	@echo "  Use case:        $(USE_CASE_LOWER)"
	@echo "  Scenescape UI:   https://localhost"
	@echo "  Login:           admin / $$(grep SUPASS docker/.env | cut -d= -f2-)"
	@if [ "$(ENABLE_UI_LOWER)" = "true" ]; then \
		echo "  SAD-DASHBOARD UI:       http://localhost:7860"; \
		if [ "$(ENABLE_SEARCH_LOWER)" = "true" ]; then \
			echo "  Recall UI: http://localhost:7860/recall"; \
		fi; \
	else \
		echo "  SAD-DASHBOARD UI:       DISABLED (ENABLE_UI=false)"; \
	fi
	@echo ""
	@echo "To stop: make down"
	@if [ -f /tmp/swlp-auto-stop.pid ]; then \
		kill -- -$$(cat /tmp/swlp-auto-stop.pid) 2>/dev/null || kill $$(cat /tmp/swlp-auto-stop.pid) 2>/dev/null || true; \
		rm -f /tmp/swlp-auto-stop.pid; \
	fi
	@if [ "$(AUTO_STOP_MINUTES)" -gt 0 ] 2>/dev/null; then \
		echo ""; \
		echo "=== Auto-shutdown scheduled in $(AUTO_STOP_MINUTES) minutes (detached; log: /tmp/swlp-auto-stop.log) ==="; \
		setsid sh -c 'sleep '`expr $(AUTO_STOP_MINUTES) \* 60`'; cd "$(CURDIR)" && $(MAKE) down' </dev/null >/tmp/swlp-auto-stop.log 2>&1 & \
		echo $$! > /tmp/swlp-auto-stop.pid; \
	fi
endif

.PHONY: down
ifeq ($(SEARCH_ONLY_LOWER),true)
# SEARCH_ONLY=true → tear down only the standalone search/recall stack.
down:
	@$(MAKE) down-search
else
.PHONY: cleanup-all-scenes
cleanup-all-scenes:
	@if [ -z "$$(docker ps --filter label=com.docker.compose.project=storewide-lp --filter label=com.docker.compose.service=web --format '{{.ID}}')" ]; then \
		echo "SceneScape is already stopped; skipping scene cleanup."; \
		exit 0; \
	fi; \
	for zone_config in configs/usecase/*/zone_config.json; do \
		if [ -f "$$zone_config" ]; then \
			echo "Cleaning SceneScape scene from $$zone_config"; \
			ZONE_CONFIG="$(CURDIR)/$$zone_config" $(MAKE) -C $(SCENESCAPE_DIR) APP_DIR=$(CURDIR) cleanup-scene || true; \
		fi; \
	done

down:
	@$(MAKE) cleanup-all-scenes || true
	@BRIDGE=$$(docker ps -a --filter name=vss-recall-bridge --format '{{.Names}}' | head -n1); \
	if [ -n "$$BRIDGE" ]; then \
		docker network disconnect $(LP_NETWORK) "$$BRIDGE" 2>/dev/null || true; \
	fi
	@if [ "$(ENABLE_SEARCH_LOWER)" = "true" ]; then \
		$(SEARCH_ENV) $(COMPOSE_FULL) --profile ui --profile recall-ui down --remove-orphans; \
	else \
		$(COMPOSE_ALL) --profile ui down --remove-orphans; \
	fi
	@# Best-effort: also stop a standalone search stack (from `make up MODE=search`),
	@# which the combined compose files above don't know about. No-op if none running.
	@$(SEARCH_ENV) $(COMPOSE_SEARCH) --profile recall-ui --profile standalone-rtsp down --remove-orphans || true
	@-docker volume rm storewide-lp_vol-db storewide-lp_vol-migrations 2>/dev/null || true
	@-docker volume rm storewide-lp_seaweedfs-data 2>/dev/null || true
endif


# Scenescape only (without LP services)
.PHONY: run-scenescape
run-scenescape:
	@$(MAKE) -C $(SCENESCAPE_DIR) APP_DIR=$(CURDIR) run

.PHONY: down-scenescape
down-scenescape:
	@$(MAKE) cleanup-all-scenes
	@$(MAKE) -C $(SCENESCAPE_DIR) APP_DIR=$(CURDIR) down
	@-docker volume rm storewide-lp_vol-db storewide-lp_vol-migrations 2>/dev/null || true

.PHONY: export-scene
export-scene:
	@$(MAKE) -C $(SCENESCAPE_DIR) APP_DIR=$(CURDIR) export-scene

.PHONY: logs
logs:
	$(COMPOSE_ALL) logs -f

.PHONY: status
status:
	$(COMPOSE_ALL) ps

# ---- LP-Only (Scenescape must be running separately) ----

.PHONY: run-lp
run-lp:
ifeq ($(REGISTRY_LOWER),true)
	@echo "Pulling LP images from $(REGISTRY_URL)..."
	DOCKER_REGISTRY=$(REGISTRY_URL) $(COMPOSE_ALL) pull  behavioral-analysis swlp-suspicious-ui
else
	@echo "Building LP images..."
	$(COMPOSE_ALL) build  behavioral-analysis swlp-suspicious-ui
endif
	@echo "Starting LP services only (SceneScape must be running)..."
	$(COMPOSE_ALL) up -d  behavioral-analysis swlp-suspicious-ui

.PHONY: down-lp
down-lp:
	$(COMPOSE_LP) down



# ---- Search Stack (VSS search services + recall bridge + investigator UI) ----
# Self-contained: the recall bridge ingests clips from a mounted source file
# (file ingest), so it does NOT need Scenescape or the suspicious-activity stack.
SEARCH_REGISTRY ?= intel/
EMBEDDING_MODEL_NAME ?= CLIP/clip-vit-b-32
# Search-stack images share the same TAG as the main LP images (exported above).
SEARCH_ENV := REGISTRY=$(SEARCH_REGISTRY) TAG=$(TAG) EMBEDDING_MODEL_NAME=$(EMBEDDING_MODEL_NAME)
COMPOSE_SEARCH := docker compose --project-directory . -f docker/docker-compose.search.yaml

# Single combined invocation: scenescape + LP (+ cameras override + ui profile) + search.
# Lets `make up`/`make down` manage everything in ONE docker compose command/project.
# The consolidated override disables the search stack's postgres-service and points
# the VSS pipeline-manager at the shared SceneScape `pgserver`.
COMPOSE_FULL := $(COMPOSE_ALL) -f docker/docker-compose.search.yaml -f docker/docker-compose.search-consolidated.yaml

.PHONY: run-search
run-search:
	@echo "=== Starting search stack (VSS search + recall bridge + investigator UI) ==="
	@# Cancel any pending auto-shutdown scheduled by an earlier `make up`, so it
	@# doesn't tear down this standalone search stack partway through.
	@if [ -f /tmp/swlp-auto-stop.pid ]; then \
		kill -- -$$(cat /tmp/swlp-auto-stop.pid) 2>/dev/null || kill $$(cat /tmp/swlp-auto-stop.pid) 2>/dev/null || true; \
		rm -f /tmp/swlp-auto-stop.pid; \
		echo "  (cancelled a pending auto-shutdown from an earlier 'make up')"; \
	fi
	@if [ "$(REGISTRY)" = "true" ]; then \
		echo "Pulling recall bridge + UI from registry (no local build)..."; \
		$(SEARCH_ENV) $(COMPOSE_SEARCH) --profile recall-ui pull vss-recall-bridge swlp-recall-ui; \
		$(SEARCH_ENV) $(COMPOSE_SEARCH) --profile recall-ui --profile standalone-rtsp up -d --no-build; \
	else \
		echo "Building recall bridge + UI locally..."; \
		$(SEARCH_ENV) $(COMPOSE_SEARCH) --profile recall-ui --profile standalone-rtsp up -d --build; \
	fi
	@echo ""
	@echo "Search services running:"
	@echo "  Recall UI:  http://localhost:$${RECALL_UI_PORT:-7860}/recall"
	@echo ""
	@echo "To stop: make down"

# Backend-only search stack (no swlp-recall-ui). Used by `make up`, where the
# unified dashboard UI (swlp-suspicious-ui) serves /recall. The recall bridge is
# attached to the LP network (with its service alias) so the dashboard UI can
# reach it by name within the combined stack.
LP_NETWORK ?= storewide-lp_storewide-lp

.PHONY: down-search
down-search:
	$(SEARCH_ENV) $(COMPOSE_SEARCH) --profile recall-ui --profile standalone-rtsp down --remove-orphans

.PHONY: logs-search
logs-search:
	$(SEARCH_ENV) $(COMPOSE_SEARCH) logs -f

.PHONY: status-search
status-search:
	$(SEARCH_ENV) $(COMPOSE_SEARCH) ps



# Patch graph.pbtxt device to match TARGET_DEVICE from configs/.env.example
.PHONY: patch-device
patch-device:
	@TARGET_DEVICE=$$(grep '^TARGET_DEVICE=' configs/.env.example 2>/dev/null | cut -d= -f2- || echo GPU); \
	VLM_MODEL=$$(grep '^VLM_MODEL_NAME=' configs/.env.example 2>/dev/null | cut -d= -f2- || echo Qwen/Qwen2.5-VL-7B-Instruct); \
	GRAPH_FILE=models/vlm_models/$${VLM_MODEL}/graph.pbtxt; \
	if [ -f "$$GRAPH_FILE" ]; then \
		CURRENT=$$(grep -oP '(?<=device: ")[^"]+' "$$GRAPH_FILE" || true); \
		if [ "$$CURRENT" != "$$TARGET_DEVICE" ]; then \
			sed -i "s|device: \"$$CURRENT\"|device: \"$$TARGET_DEVICE\"|" "$$GRAPH_FILE"; \
			echo "  ✓ graph.pbtxt device updated: $$CURRENT → $$TARGET_DEVICE"; \
		else \
			echo "  ✓ graph.pbtxt device already set to $$TARGET_DEVICE"; \
		fi \
	fi

# ---- Stream Density & Benchmarking ----

PERF_TOOLS_DIR := ../performance-tools/benchmark-scripts
PERF_TOOLS_DOCKER_DIR := ../performance-tools/docker
SWLP_STREAM_DENSITY := $(PERF_TOOLS_DIR)/swlp_stream_density.py
# The benchmark helper must read/write the same zone_config.json that `make up` initialised with.
BENCHMARK_ENV := RESOURCE_CONFIG=$(RESOURCE_CONFIG) ZONE_CONFIG="$(abspath $(USECASE_ZONE_CONFIG))"

# Benchmark image configuration
BENCHMARK_IMAGE ?= retail-benchmark:2026.2.0
REGISTRY_BENCHMARK ?= intel/retail-benchmark:$(TAG)

.PHONY: fetch-benchmark
fetch-benchmark: ## Pull benchmark image from registry
	@echo "Fetching benchmark image from registry..."
	docker pull $(REGISTRY_BENCHMARK)
	docker tag $(REGISTRY_BENCHMARK) $(BENCHMARK_IMAGE)
	@echo "Benchmark image ready: $(BENCHMARK_IMAGE)"

.PHONY: build-benchmark
build-benchmark: ## Build benchmark Docker image
	@echo "Building benchmark Docker image..."
	@if [ "$(REGISTRY)" = "true" ]; then \
		$(MAKE) fetch-benchmark; \
	else \
		cd $(PERF_TOOLS_DOCKER_DIR) && $(MAKE) build-benchmark; \
	fi
	@echo "Benchmark image built: $(BENCHMARK_IMAGE)"

# Benchmark configuration (override via env or CLI)
BENCHMARK_TARGET_LATENCY_MS ?= 10000
BENCHMARK_LATENCY_METRIC ?= avg
BENCHMARK_SCENE_INCREMENT ?= 1
BENCHMARK_INIT_DURATION ?= 90
BENCHMARK_STABILISE_DURATION ?= 30
BENCHMARK_MAX_ITERATIONS ?= 50
BENCHMARK_MIN_THROUGHPUT_RATIO ?= 0.5

# Short-name aliases
ifdef TARGET_LATENCY_MS
BENCHMARK_TARGET_LATENCY_MS := $(TARGET_LATENCY_MS)
endif
ifdef LATENCY_METRIC
BENCHMARK_LATENCY_METRIC := $(LATENCY_METRIC)
endif
ifdef SCENE_INCREMENT
BENCHMARK_SCENE_INCREMENT := $(SCENE_INCREMENT)
endif

BENCHMARK_VENV := cd $(PERF_TOOLS_DIR) && \
	python3 -m venv venv 2>/dev/null && \
	. venv/bin/activate && \
	pip3 install -q -r requirements.txt && \
	pip3 install -q -e . && \
	cd $(CURDIR) && \
	export PYTHONPATH=$(PERF_TOOLS_DIR):$$PYTHONPATH

.PHONY: benchmark
benchmark: ## Run a single-scene benchmark (1 scene, measure latency)
	@$(MAKE) up ENABLE_UI=false AUTO_STOP_MINUTES=0
	@echo "╔══════════════════════════════════════════════════════════════════╗"
	@echo "║       SWLP Benchmark — Single Scene                             ║"
	@echo "╚══════════════════════════════════════════════════════════════════╝"
	@echo "  Target Latency: $(BENCHMARK_TARGET_LATENCY_MS)ms"
	@echo "  Results Dir:    $(RESULTS_PATH)"
	@echo ""
	mkdir -p $(RESULTS_PATH)
	$(BENCHMARK_VENV) && \
	$(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) run $(CURDIR) \
		--single_run \
		--scenes 1 \
		--target_latency_ms $(BENCHMARK_TARGET_LATENCY_MS) \
		--latency_metric $(BENCHMARK_LATENCY_METRIC) \
		--init_duration $(BENCHMARK_INIT_DURATION) \
		--stabilise_duration $(BENCHMARK_STABILISE_DURATION) \
		--results_dir $(CURDIR)/$(RESULTS_PATH); \
	rc=$$?; $(MAKE) down; $(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) clean $(CURDIR) || true; exit $$rc

.PHONY: benchmark-stream-density
benchmark-stream-density: ## Iteratively increase scenes until latency threshold is reached
	@$(MAKE) up ENABLE_UI=false AUTO_STOP_MINUTES=0
	@echo "╔══════════════════════════════════════════════════════════════════╗"
	@echo "║       SWLP Stream Density — Scene-Based Latency Scaling         ║"
	@echo "╚══════════════════════════════════════════════════════════════════╝"
	@echo "  Target Latency:   $(BENCHMARK_TARGET_LATENCY_MS)ms"
	@echo "  Latency Metric:   $(BENCHMARK_LATENCY_METRIC)"
	@echo "  Min Throughput:   $(BENCHMARK_MIN_THROUGHPUT_RATIO)"
	@echo "  Scene Increment:  +$(BENCHMARK_SCENE_INCREMENT) per iteration"
	@echo "  Init Duration:    $(BENCHMARK_INIT_DURATION)s"
	@echo "  Stabilise:        $(BENCHMARK_STABILISE_DURATION)s"
	@echo "  Max Iterations:   $(BENCHMARK_MAX_ITERATIONS)"
	@echo "  Results Dir:      $(RESULTS_PATH)"
	@echo ""
	mkdir -p $(RESULTS_PATH)
	$(BENCHMARK_VENV) && \
	$(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) run $(CURDIR) \
		--target_latency_ms $(BENCHMARK_TARGET_LATENCY_MS) \
		--latency_metric $(BENCHMARK_LATENCY_METRIC) \
		--scene_increment $(BENCHMARK_SCENE_INCREMENT) \
		--init_duration $(BENCHMARK_INIT_DURATION) \
		--stabilise_duration $(BENCHMARK_STABILISE_DURATION) \
		--max_iterations $(BENCHMARK_MAX_ITERATIONS) \
		--min_throughput_ratio $(BENCHMARK_MIN_THROUGHPUT_RATIO) \
		--results_dir $(CURDIR)/$(RESULTS_PATH); \
	rc=$$?; $(MAKE) down; $(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) clean $(CURDIR) || true; exit $$rc

.PHONY: consolidate-metrics
consolidate-metrics: ## Consolidate benchmark metrics from results/ into a CSV
	@echo "╔══════════════════════════════════════════════════════════════════╗"
	@echo "║                   Consolidating Metrics                        ║"
	@echo "╚══════════════════════════════════════════════════════════════════╝"
	$(BENCHMARK_VENV) && \
	python3 $(PERF_TOOLS_DIR)/consolidate_multiple_run_of_metrics.py \
		--root_directory $(CURDIR)/$(RESULTS_PATH) \
		--output $(CURDIR)/$(RESULTS_PATH)/consolidated_metrics.csv
	@echo ""
	@echo "Results written to: $(RESULTS_PATH)/consolidated_metrics.csv"

.PHONY: stream-density
stream-density: benchmark-stream-density ## Alias for benchmark-stream-density

.PHONY: generate-stream-density
generate-stream-density: gen-zone-config
	@echo "Generating stream-density overrides only..."
	$(BENCHMARK_VENV) && \
	$(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) generate $(CURDIR)
	@echo "To start: make demo"

.PHONY: clean-stream-density
clean-stream-density:
	$(BENCHMARK_VENV) && \
	$(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) clean $(CURDIR)

.PHONY: down-stream-density
down-stream-density:
	$(BENCHMARK_VENV) && \
	$(BENCHMARK_ENV) python3 $(SWLP_STREAM_DENSITY) down $(CURDIR)

# ---- Build ----

.PHONY: build
build:
	$(COMPOSE_SCENESCAPE) build

.PHONY: build-lp
build-lp: ## Build LP container images (swlp-service, behavioral-analysis, swlp-suspicious-ui)
	docker build -t intel/swlp-behavioral-analysis:$(TAG) -f behavioral-analysis/Dockerfile behavioral-analysis/
	docker build -t intel/swlp-service:$(TAG) -f swlp-service/Dockerfile .
	docker build -t intel/swlp-suspicious-ui:$(TAG) -f ui/Dockerfile ui/

# ---- Cleanup ----

.PHONY: clean
clean:
	-$(COMPOSE_SCENESCAPE) down -v
	-$(COMPOSE_LP) down -v 2>/dev/null || true

.PHONY: clean-secrets
clean-secrets:
	rm -rf $(SCENESCAPE_DIR)/secrets/ca $(SCENESCAPE_DIR)/secrets/certs $(SCENESCAPE_DIR)/secrets/django
	rm -rf $(SCENESCAPE_DIR)/secrets/pgserver $(SCENESCAPE_DIR)/secrets/supass
	rm -f $(SCENESCAPE_DIR)/secrets/controller.auth $(SCENESCAPE_DIR)/secrets/browser.auth $(SCENESCAPE_DIR)/secrets/calibration.auth
	rm -f docker/.env

.PHONY: clean-all
clean-all: clean clean-secrets
	rm -rf $(SAMPLE_DATA_DIR)/*.ts

# ---- Help ----

.PHONY: help
help:
	@echo "Storewide Loss Prevention - Available targets:"
	@echo ""
	@echo "  Full Stack (Scenescape + LP, using pre-built images):"
	@echo "    make run-scenescape  - Single command: init + models + start"
	@echo "    make demo            - Initialize and start everything"
	@echo "    make download-models - Download OpenVINO AI models"
	@echo "    make download-sample-data - Download sample video from CAMERA_URL"
	@echo "    make down            - Stop all services"
	@echo "    make down-scenescape - Stop Scenescape only"
	@echo "    make logs            - Follow logs"
	@echo "    make status          - Show service status"
	@echo ""
	@echo "  LP-Only (Scenescape must be running separately):"
	@echo "    make demo-lp         - Start LP services only"
	@echo "    make down-lp         - Stop LP services"
	@echo ""
	@echo "  Build:"
	@echo "    make build           - Build LP container images"
	@echo ""
	@echo "  Stream Density & Benchmarking:"	@echo "    make fetch-benchmark           - Pull benchmark image from registry"
	@echo "    make build-benchmark           - Build benchmark Docker image"	@echo "    make benchmark                 - Single-scene benchmark (1 scene)"
	@echo "    make benchmark-stream-density  - Increase scenes until latency threshold"
	@echo "    make consolidate-metrics       - Consolidate metrics to CSV"
	@echo "    make stream-density            - Alias for benchmark-stream-density"
	@echo "    make generate-stream-density   - Generate overrides only (no start)"
	@echo "    make clean-stream-density      - Revert to single camera"
	@echo ""
	@echo "  Cleanup:"
	@echo "    make clean           - Stop and remove containers + volumes"
	@echo "    make clean-secrets   - Remove generated secrets and .env"
	@echo "    make clean-all       - Clean everything including videos"
	@echo ""
	@echo "  Prerequisites:"
	@echo "    - Docker with Compose v2"
	@echo "    - openssl, python3, curl"
	@echo "    - Internet access (to download sample videos)"
	@echo ""
	@echo "  Device Configuration:"
	@echo "    make up DEVICE=all-gpu-cpu.env - GPU decode + GPU detect + CPU reid (default)"
	@echo "    make up DEVICE=all-gpu.env     - GPU decode + GPU detect + GPU reid"
	@echo "    make up DEVICE=all-cpu.env     - CPU decode + CPU detect + CPU reid"
	@echo "    Resource configs: configs/res/all-gpu.env, configs/res/all-cpu.env"
