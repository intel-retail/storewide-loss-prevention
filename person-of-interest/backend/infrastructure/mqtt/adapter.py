"""MQTT adapter for Scenescape event ingestion."""

from __future__ import annotations

import json
import logging
import re
import ssl
import threading
import time
from collections import deque
from typing import Any, Callable, Hashable, Optional

import paho.mqtt.client as mqtt

from backend.core.config import get_config

log = logging.getLogger("poi.mqtt")

# Primary camera topic: scenescape/data/camera/{camera_id}
# Contains face sub_objects with face-reidentification-retail-0095 embeddings
# — same embedding space as POI enrollment model.
_CAMERA_TOPIC_RE = re.compile(r"scenescape/data/camera/[^/]+$")

# External scene topic: scenescape/external/{scene_id}/person
# Carries global UUID, reid_state, and body-reid embeddings (person-reidentification-retail-0277).
# Body embeddings are a DIFFERENT space from face enrollment — used for monitoring only.
_EXTERNAL_TOPIC_RE = re.compile(r"scenescape/external/[^/]+/person$")
_EXTERNAL_TOPIC = "scenescape/external/+/person"

# Regulated scene topic: scenescape/regulated/scene/{scene_id}  — camera_bounds mapping
_REGULATED_TOPIC_RE = re.compile(r"scenescape/regulated/scene/[^/]+$")
_REGULATED_TOPIC = "scenescape/regulated/scene/+"

# Native region event topic: scenescape/event/region/{scene_id}/{region_id}/{suffix}
# Scenescape sends explicit entered/exited lists with server-computed dwell time.
_REGION_EVENT_TOPIC = "scenescape/event/region/+/+/+"
_REGION_EVENT_RE = re.compile(
    r"scenescape/event/region/(?P<scene_id>[^/]+)/(?P<region_id>[^/]+)/(?P<suffix>[^/]+)$"
)

# Image topic: scenescape/image/camera/{camera_id}
# Published by sscape_adapter on every getimage command — same processFrame() call as
# the detection, so the image message arrives BEFORE the detection on this same connection.
_IMAGE_TOPIC_RE = re.compile(r"scenescape/image/camera/(?P<camera_id>[^/]+)$")
_IMAGE_TOPIC = "scenescape/image/camera/+"

# Minimum interval between "dropped stale detections" warnings.
_DROP_LOG_INTERVAL_S = 30.0


class _CoalescingQueue:
    """FIFO work queue where a keyed item replaces the pending item with the
    same key in place (latest wins).

    Keyed items (camera detections) therefore never back up by more than one
    message per key: when the consumer is slower than the publisher it sees
    fewer, fresh messages instead of an ever-growing backlog.  Unkeyed items
    are always delivered, in order.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._order: deque = deque()  # (key, item); key None = unkeyed
        self._latest: dict[Hashable, Any] = {}
        self._closed = False
        self.dropped = 0

    def put(self, item: Any, key: Optional[Hashable] = None) -> None:
        with self._cond:
            if key is None:
                self._order.append((None, item))
            elif key in self._latest:
                self._latest[key] = item
                self.dropped += 1
                return
            else:
                self._latest[key] = item
                self._order.append((key, None))
            self._cond.notify()

    def get(self) -> Optional[Any]:
        """Block until an item is available; return None once closed."""
        with self._cond:
            while not self._order and not self._closed:
                self._cond.wait()
            if self._closed:
                return None
            key, item = self._order.popleft()
            if key is not None:
                item = self._latest.pop(key)
            return item

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class MQTTAdapter:
    """Adapter Pattern — wraps paho-mqtt to subscribe to Scenescape events.

    The paho network thread only decodes messages, caches camera frames and
    queues events; the handlers run on a single worker thread.  Camera
    detection messages are coalesced per camera (latest wins), so a backend
    slower than the camera frame rate processes fewer frames instead of
    falling further and further behind.  All other topics are delivered
    without loss and in order.
    """

    def __init__(self, on_event: Callable[..., None],
                 on_region_event: Optional[Callable[[str, dict], None]] = None,
                 on_native_region_event: Optional[Callable[[str, str, dict], None]] = None) -> None:
        self._cfg = get_config()
        self._on_event = on_event
        self._on_region_event = on_region_event
        self._on_native_region_event = on_native_region_event
        self._client: Optional[mqtt.Client] = None
        self._running = False
        self._queue = _CoalescingQueue()
        self._worker: Optional[threading.Thread] = None
        self._dropped_logged = 0
        self._last_drop_log = 0.0

    @property
    def dropped_messages(self) -> int:
        """Camera detection messages superseded by a newer one before processing."""
        return self._queue.dropped

    def start(self) -> None:
        self._worker = threading.Thread(target=self._worker_loop, name="poi-mqtt-worker", daemon=True)
        self._worker.start()

        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.on_disconnect = self._on_disconnect
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)

        if self._cfg.mqtt_ca_cert:
            self._client.tls_set(
                ca_certs=self._cfg.mqtt_ca_cert,
                cert_reqs=ssl.CERT_REQUIRED,
                tls_version=ssl.PROTOCOL_TLS_CLIENT,
            )
            # Skip hostname verification for self-signed certs (CN may not match broker hostname).
            # Controlled by MQTT_TLS_INSECURE env var (default: true for Scenescape compatibility).
            self._client.tls_insecure_set(self._cfg.mqtt_tls_insecure)

        log.info("Connecting to MQTT %s:%d", self._cfg.mqtt_host, self._cfg.mqtt_port)
        self._client.connect(self._cfg.mqtt_host, self._cfg.mqtt_port)
        self._running = True
        self._client.loop_start()

    def stop(self) -> None:
        self._running = False
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
            log.info("MQTT disconnected")
        self._queue.close()
        if self._worker is not None:
            self._worker.join(timeout=5)

    def _on_connect(self, client, userdata, flags, rc, properties=None) -> None:
        if rc == 0:
            # Subscribe to camera topic — face sub_objects have face-reid embeddings
            # (same model/space as enrollment) → primary source for FAISS matching
            camera_topic = self._cfg.mqtt_topic_event
            if camera_topic:
                client.subscribe(camera_topic)
                log.info("MQTT connected, subscribed to camera topic: %s", camera_topic)

            # Subscribe to external topic for monitoring (reid_state, UUIDs)
            client.subscribe(_EXTERNAL_TOPIC)
            log.info("MQTT subscribed to external topic (monitoring): %s", _EXTERNAL_TOPIC)

            # Subscribe to regulated scene topic for UUID→camera_bounds mapping
            if self._on_region_event is not None:
                client.subscribe(_REGULATED_TOPIC)
                log.info("MQTT subscribed to regulated scene topic (camera_bounds): %s", _REGULATED_TOPIC)
                # Subscribe to native region event topic for entry/exit with dwell
                client.subscribe(_REGION_EVENT_TOPIC)
                log.info("MQTT subscribed to native region event topic: %s", _REGION_EVENT_TOPIC)

            # Subscribe to image topic — same connection as detections so images
            # arrive BEFORE the corresponding detection message (in-order delivery).
            # The frame is cached in thumbnail._inline_cache and grabbed synchronously
            # by the consumer when it processes the detection — zero timing gap.
            client.subscribe(_IMAGE_TOPIC)
            log.info("MQTT subscribed to image topic: %s", _IMAGE_TOPIC)
        else:
            log.error("MQTT connection failed: rc=%s", rc)

    def _on_message(self, client, userdata, msg) -> None:
        """Runs on the paho network thread: keep it to decoding and queueing."""
        if not self._running:
            return
        received_ms = int(time.time() * 1000)
        try:
            payload = json.loads(msg.payload)

            # Image topic: cache the frame so the detection for the same frame
            # can be paired with it.  The image is published by sscape_adapter
            # BEFORE the detection for the same frame (same processFrame() call,
            # same connection), so by the time the detection arrives the frame
            # is cached.
            m = _IMAGE_TOPIC_RE.match(msg.topic)
            if m:
                b64 = payload.get("image")
                ts  = payload.get("timestamp", "")
                if b64:
                    from backend.utils.thumbnail import notify_frame
                    notify_frame(m.group("camera_id"), ts, b64)
                return  # image messages are not forwarded to event handlers

            if _CAMERA_TOPIC_RE.match(msg.topic):
                # Pair the detection with its frame now: by the time the worker
                # runs, the cache may already hold a newer frame.
                from backend.utils.thumbnail import peek_inline_frame
                camera_id = msg.topic.rsplit("/", 1)[-1]
                frame_b64 = peek_inline_frame(camera_id, payload.get("timestamp", ""))
                self._queue.put((msg.topic, payload, received_ms, frame_b64), key=msg.topic)
            else:
                self._queue.put((msg.topic, payload, received_ms, None))
        except json.JSONDecodeError:
            log.warning("Invalid JSON on %s", msg.topic)
        except Exception:
            log.exception("Error queueing MQTT message on %s", msg.topic)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            topic, payload, received_ms, frame_b64 = item
            try:
                self._dispatch(topic, payload, received_ms, frame_b64)
            except Exception:
                log.exception("Error handling MQTT message on %s", topic)
            self._log_drops()

    def _dispatch(self, topic: str, payload: dict, received_ms: int,
                  frame_b64: Optional[str]) -> None:
        if self._on_region_event is not None and _REGULATED_TOPIC_RE.match(topic):
            self._on_region_event(topic, payload)
        elif self._on_native_region_event is not None:
            rm = _REGION_EVENT_RE.match(topic)
            if rm:
                self._on_native_region_event(rm.group("scene_id"), rm.group("region_id"), payload)
                return
        if _CAMERA_TOPIC_RE.match(topic):
            self._on_event(topic, payload, received_ms=received_ms, frame_b64=frame_b64)
        elif _EXTERNAL_TOPIC_RE.match(topic):
            self._on_event(topic, payload)

    def _log_drops(self) -> None:
        dropped = self._queue.dropped
        now = time.monotonic()
        if dropped > self._dropped_logged and now - self._last_drop_log >= _DROP_LOG_INTERVAL_S:
            log.warning(
                "MQTT consumer slower than camera rate: skipped %d stale detection "
                "message(s) (%d total)", dropped - self._dropped_logged, dropped,
            )
            self._dropped_logged = dropped
            self._last_drop_log = now

    def _on_disconnect(self, client, userdata, flags, rc, properties=None) -> None:
        if self._running:
            log.warning("MQTT disconnected (rc=%s), reconnecting...", rc)

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected()
