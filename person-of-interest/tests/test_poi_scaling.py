# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from benchmark import poi_scaling as scaling


class CameraReadinessTest(unittest.TestCase):
    def test_scale_only_starts_camera_services_after_poi_enrollment(self):
        with ExitStack() as stack:
            for name in ("set_stream_density", "generate_cameras_override", "reinit_env",
                         "write_env_var", "generate_dlstreamer_config", "_wait_for_web_healthy",
                         "_delete_cloned_scenes", "_wait_for_camera_rtsp_ready", "_wait_for_first_detection"):
                stack.enter_context(patch.object(scaling, name))
            stack.enter_context(patch.object(scaling, "read_zone_config", return_value={}))
            stack.enter_context(patch.object(scaling, "_scenescape_import_scene", return_value=("id", "cam")))
            stack.enter_context(patch.object(scaling.time, "sleep"))
            stack.enter_context(patch.object(scaling.subprocess, "run"))
            compose = stack.enter_context(patch.object(scaling, "docker_compose"))
            for scenes in (1, 5):
                compose.reset_mock()
                scaling.scale_pipeline_services(".", scenes)
                starts = [c.args[1].split() for c in compose.call_args_list if c.args[1].startswith("up ")]
                for start in starts:
                    targets = [arg for arg in start[1:] if not arg.startswith("-")]
                    self.assertTrue(targets)
                    self.assertTrue(all(t.startswith(("lp-video", "lp-cams")) for t in targets))
                if scenes == 5:
                    self.assertIn("lp-video-5", starts[0])
                    self.assertNotIn("lp-video-6", starts[0])
                    self.assertIn("lp-cams-6", starts[1])
                    self.assertIn("lp-video-6", starts[-1])

    @patch.object(scaling.time, "sleep")
    @patch.object(scaling.subprocess, "run")
    def test_detection_must_identify_the_exact_camera_on_the_same_line(self, run, sleep):
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "POI match: camera=Camera_01\n"
                                        "MQTT image subscriber connected: camera=Camera_01-6\n"
                                        "Face embedding found: camera=Camera_01-60 person=1\n"
                                        "No face embedding for camera=Camera_01-6 person=1", ""),
            subprocess.CompletedProcess([], 0, "Face embedding found: camera=Camera_01-6 person=1", ""),
        ]
        self.assertTrue(scaling._wait_for_first_detection(camera_filter="Camera_01-6"))
        sleep.assert_called_once_with(3)

    @patch.object(scaling.time, "sleep")
    @patch.object(scaling.subprocess, "run")
    def test_publisher_process_cannot_override_unready_media_path(self, run, sleep):
        def paths(ready):
            items = [{"name": "Camera_01-60", "ready": True},
                     {"name": "Camera_01-6", "ready": ready}]
            return subprocess.CompletedProcess([], 0, json.dumps({"items": items}), "")

        run.side_effect = [paths(False), subprocess.CompletedProcess([], 1, "", ""), paths(True)]
        self.assertTrue(scaling._wait_for_camera_rtsp_ready("Camera_01-6"))
        self.assertEqual(sleep.call_count, 2)
        self.assertIn("paths/list", run.call_args.args[0])

    @patch.object(scaling.time, "sleep")
    @patch.object(scaling.subprocess, "run")
    def test_publisher_fallback_without_control_api(self, run, sleep):
        run.side_effect = [subprocess.CompletedProcess([], 1, "", ""),
                           subprocess.CompletedProcess([], 0, "true\n", "")]
        self.assertTrue(scaling._wait_for_camera_rtsp_ready("Camera_01-6"))
        self.assertIn("storewide-lp-lp-cams-6-1", run.call_args.args[0])

    @patch.object(scaling, "compose_cmd", return_value="docker compose")
    @patch.object(scaling.subprocess, "run")
    def test_failed_video_start_aborts_scaling(self, run, compose):
        run.return_value = subprocess.CompletedProcess([], 1, "", "failed to start")
        with self.assertRaisesRegex(RuntimeError, "lp-video-6"):
            scaling.docker_compose(".", "up -d --force-recreate lp-video-6")
