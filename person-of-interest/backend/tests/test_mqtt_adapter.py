"""Tests for MQTTAdapter message queueing (ITEP-99400).

Camera detections are coalesced per camera (latest wins) and paired with
their frame on arrival; other topics are delivered losslessly, in order.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from backend.infrastructure.mqtt.adapter import MQTTAdapter, _CoalescingQueue
from backend.utils import thumbnail

_CAM = "scenescape/data/camera/Camera_01"
_REGION = "scenescape/event/region/scene-1/region-1/count"


def _msg(topic: str, payload: dict) -> SimpleNamespace:
    return SimpleNamespace(topic=topic, payload=json.dumps(payload).encode())


def _drain(queue: _CoalescingQueue) -> list:
    queue.close()
    items = []
    while queue._order:
        key, item = queue._order.popleft()
        items.append(queue._latest.pop(key) if key is not None else item)
    return items


def _adapter():
    on_event, on_region = MagicMock(), MagicMock()
    adapter = MQTTAdapter(on_event=on_event, on_native_region_event=on_region)
    adapter._running = True
    return adapter, on_event, on_region


def test_queue_keeps_latest_per_key_and_all_unkeyed_in_order():
    q = _CoalescingQueue()
    q.put("cam-old", key="cam")
    q.put("region-1")
    q.put("cam-new", key="cam")
    q.put("region-2")

    assert _drain(q) == ["cam-new", "region-1", "region-2"]
    assert q.dropped == 1


def test_detection_paired_with_its_frame_and_arrival_time():
    adapter, _, _ = _adapter()
    thumbnail._inline_cache.clear()
    ts1, ts2 = "2025-01-15T12:30:00.000Z", "2025-01-15T12:30:00.033Z"

    adapter._on_message(None, None, _msg("scenescape/image/camera/Camera_01",
                                         {"image": "frame-1", "timestamp": ts1}))
    adapter._on_message(None, None, _msg(_CAM, {"timestamp": ts1, "n": 1}))
    adapter._on_message(None, None, _msg(_REGION, {"n": "r1"}))
    adapter._on_message(None, None, _msg("scenescape/image/camera/Camera_01",
                                         {"image": "frame-2", "timestamp": ts2}))
    adapter._on_message(None, None, _msg(_CAM, {"timestamp": ts2, "n": 2}))
    adapter._on_message(None, None, _msg(_REGION, {"n": "r2"}))

    items = _drain(adapter._queue)
    topics = [i[0] for i in items]
    assert topics == [_CAM, _REGION, _REGION]
    topic, payload, received_ms, frame_b64 = items[0]
    assert payload["n"] == 2 and frame_b64 == "frame-2" and received_ms > 0
    assert adapter.dropped_messages == 1


def test_worker_passes_receive_time_and_frame_to_consumer():
    adapter, on_event, on_region = _adapter()
    done = threading.Event()
    on_region.side_effect = lambda *a: done.set()
    adapter._worker = threading.Thread(target=adapter._worker_loop, daemon=True)
    adapter._worker.start()

    adapter._queue.put((_CAM, {"timestamp": ""}, 1234, "snap"), key=_CAM)
    adapter._queue.put((_REGION, {"n": "r"}, 1235, None))
    assert done.wait(2)
    adapter._queue.close()
    adapter._worker.join(2)

    on_event.assert_called_once_with(_CAM, {"timestamp": ""}, received_ms=1234, frame_b64="snap")
    on_region.assert_called_once_with("scene-1", "region-1", {"n": "r"})
