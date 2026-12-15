"""Exercise the camera color boundaries offline, without a ROS master or a robot."""
import ast
import base64
from collections import deque
import logging
from pathlib import Path
import sys
from threading import RLock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
from cv_bridge import CvBridge
import numpy as np


ROOT = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]


def function_node(file, name, owner=None):
    tree = ast.parse(file.read_text(), filename=str(file))
    scope = tree if owner is None else next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    return next(node for node in scope.body if isinstance(node, ast.FunctionDef) and node.name == name)


def isolated_function(file, name, bindings, owner=None):
    node = function_node(file, name, owner)
    namespace = dict(bindings)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(file), "exec"), namespace)
    return namespace[name]


class TestCameraColorEncoding(unittest.TestCase):
    def setUp(self):
        self.bridge = CvBridge()
        self.rgb = np.zeros((64, 96, 3), dtype=np.uint8)
        self.rgb[:, :32] = (255, 13, 4)
        self.rgb[:, 32:64] = (3, 220, 9)
        self.rgb[:, 64:] = (5, 19, 247)
        self.bgr = np.ascontiguousarray(self.rgb[..., ::-1])

    def publish(self):
        path = ROOT / "third_party/aloha/aloha_scripts/realsense_publisher.py"
        program = ast.parse(path.read_text())
        swap = next(node for node in ast.walk(program) if isinstance(node, ast.Assign)
                    and ast.unparse(node.value) == "np.ascontiguousarray(color_frame[..., ::-1])")
        pack = next(node for node in ast.walk(program) if isinstance(node, ast.Expr)
                    and ast.unparse(node.value).startswith("msg.images.append(cv_bridge.cv2_to_imgmsg(color_frame"))
        message = SimpleNamespace(images=[])
        bindings = dict(np=np, cv_bridge=self.bridge, color_frame=self.bgr, msg=message)
        exec(compile(ast.Module(body=[swap, pack], type_ignores=[]), str(path), "exec"), bindings)
        return message.images[0]

    def test_wire_tag_and_pixels(self):
        frame = self.publish()
        self.assertEqual(frame.encoding, "rgb8")
        self.assertEqual(frame.step, self.rgb.shape[1] * 3)
        self.assertEqual(bytes(frame.data), self.rgb.tobytes())

    def test_robot_and_collection_receive_rgb_and_reject_old_label(self):
        for path in ("src/openpi/robot/aloha_real/robot_utils.py",
                     "third_party/aloha/aloha_scripts/robot_utils.py"):
            file = ROOT / path
            if not file.is_file():
                continue
            ros = Mock()
            node = function_node(file, "image_cb", "ImageRecorder")
            node.body = [stmt for stmt in node.body if not isinstance(stmt, ast.Import)
                         or all(alias.name != "rospy" for alias in stmt.names)]
            namespace = dict(rospy=ros, time=time, np=np)
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(file), "exec"), namespace)
            recorder = SimpleNamespace(bridge=self.bridge, _image_lock=RLock(), is_debug=False,
                                       image_histories={"cam_high": deque()}, history_window_seconds=2.0,
                                       _received_at={}, recording_frames={})
            capture = SimpleNamespace(images=[self.publish()], header=SimpleNamespace(
                stamp=SimpleNamespace(secs=123, nsecs=0), seq=1))
            namespace["image_cb"](recorder, "cam_high", capture)
            np.testing.assert_array_equal(recorder.cam_high_rgb_image, self.rgb)
            if recorder.recording_frames:
                self.assertEqual(recorder.recording_frames["cam_high"]["encoding"], "rgb8")
            valid = recorder.cam_high_rgb_image
            capture.images[0] = self.bridge.cv2_to_imgmsg(self.rgb, encoding="bgr8")
            namespace["image_cb"](recorder, "cam_high", capture)
            self.assertIs(recorder.cam_high_rgb_image, valid)
            ros.logerr_throttle.assert_called_once()

    def test_web_converts_real_rgb_and_passes_real_bgr(self):
        file = ROOT / "voice_assistant_web/backend/app/camera_bridge.py"
        if not file.is_file():
            self.skipTest("No web backend in this checkout")
        tree = ast.parse(file.read_text())
        owner = next(node.name for node in tree.body if isinstance(node, ast.ClassDef)
                     and any(isinstance(m, ast.FunctionDef) and m.name == "_image_msg_to_bgr" for m in node.body))
        decode = isolated_function(file, "_image_msg_to_bgr", dict(cv2=cv2, np=np, logging=logging), owner)
        bridge = SimpleNamespace(_error=None)
        np.testing.assert_array_equal(decode(bridge, self.publish()), self.bgr)
        np.testing.assert_array_equal(decode(bridge, self.bridge.cv2_to_imgmsg(self.bgr, encoding="bgr8")), self.bgr)

    def test_rollout_jpeg_preserves_red_and_blue(self):
        file = ROOT / "src/openpi/robot/aloha_real/auto_rollout.py"
        if not file.is_file():
            self.skipTest("No rollout backend in this checkout")
        encode = isolated_function(file, "_encode", dict(cv2=cv2, np=np))
        encoded_rgb, dims = encode(self.rgb, "rgb8")
        encoded_bgr, _ = encode(self.bgr, "bgr8")
        self.assertEqual(encoded_rgb, encoded_bgr)
        self.assertEqual(dims, [64, 96])
        decoded = cv2.imdecode(np.frombuffer(encoded_rgb, np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_allclose(decoded[32, [16, 48, 80]].astype(float),
                                   self.bgr[32, [16, 48, 80]].astype(float), atol=4)

    def test_sol_png_preserves_rgb(self):
        file = ROOT / "src/openpi/serving/binary_twist_sol_images.py"
        if not file.is_file():
            self.skipTest("No binary or three-task Sol image encoder in this checkout")
        import io
        from PIL import Image
        png_url = isolated_function(file, "png_url", dict(io=io, base64=base64, Image=Image, np=np))
        image_bytes = base64.b64decode(png_url(self.rgb).split(",", 1)[1])
        np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(image_bytes))), self.rgb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
