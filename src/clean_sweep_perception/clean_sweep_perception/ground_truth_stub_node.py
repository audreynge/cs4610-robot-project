"""Publishes known litter positions in the same format as the real perception node.

Lets navigation, manipulation and the state machine be developed in simulation
before the detector is ready. Swap this node for the real one without changing
any consumer.

Topics / services:
    litter/objects  (clean_sweep_interfaces/LitterObjectArray), published periodically
    litter/detections  (synthetic frame stream for mission startup)
    litter/detect, litter/scan, litter/refine, litter/set_state

Run this in place of the detector and registry. Scan and refine return scene
positions without moving the head.
"""

import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from clean_sweep_interfaces.msg import LitterObject, LitterObjectArray
from clean_sweep_interfaces.srv import DetectLitter, RefineLitter, ScanForLitter, SetLitterState
from rclpy.node import Node

from clean_sweep_perception.sorting import BinRules
from clean_sweep_perception.stub_scene import StubScene, load_stub_scene


class GroundTruthStubNode(Node):
    def __init__(self):
        super().__init__("ground_truth_stub")
        objects_file = self.declare_parameter("objects_file", "").value
        publish_rate = self.declare_parameter("publish_rate", 2.0).value
        bins_file = self.declare_parameter("bins_file", "").value

        if not objects_file:
            raise RuntimeError("parameter 'objects_file' is required")
        self._scene: StubScene = load_stub_scene(objects_file)
        self._bins = BinRules.from_yaml(bins_file or os.path.join(
            get_package_share_directory("clean_sweep_perception"), "config", "bins.yaml"))
        self.get_logger().info(
            f"Loaded {len(self._scene.objects)} objects from {objects_file}"
        )

        self._states = dict.fromkeys(range(1, len(self._scene.objects) + 1), LitterObject.STATE_CONFIRMED)
        self._detections = self.create_publisher(LitterObjectArray, "litter/detections", 10)
        self._publisher = self.create_publisher(LitterObjectArray, "litter/objects", 10)
        self.create_service(DetectLitter, "litter/detect", self._on_detect)
        self.create_service(ScanForLitter, "litter/scan", self._on_scan)
        self.create_service(RefineLitter, "litter/refine", self._on_refine)
        self.create_service(SetLitterState, "litter/set_state", self._on_set_state)
        self.create_timer(1.0 / publish_rate, self._publish)

    def _build_objects(self) -> list[LitterObject]:
        stamp = self.get_clock().now().to_msg()
        msgs = []
        for index, obj in enumerate(self._scene.objects):
            msg = LitterObject()
            msg.id = index + 1
            msg.label = obj.label
            msg.label_confidence = 1.0
            msg.detection_confidence = 1.0
            msg.bin = self._bins.bin_for(obj.label, 1.0)
            msg.position.header.frame_id = self._scene.frame_id
            msg.position.header.stamp = stamp
            msg.position.point.x, msg.position.point.y, msg.position.point.z = obj.position
            msg.width = obj.width
            msg.height = obj.height
            msg.depth_valid = True
            msg.state = self._states[msg.id]
            msgs.append(msg)
        return msgs

    def _publish(self):
        array = LitterObjectArray()
        array.header.frame_id = self._scene.frame_id
        array.header.stamp = self.get_clock().now().to_msg()
        array.objects = self._build_objects()
        self._publisher.publish(array)
        self._detections.publish(array)

    def _on_detect(self, _request, response):
        response.objects = self._build_objects()
        return response


    def _on_scan(self, _request, response):
        response.success = True
        response.objects = [obj for obj in self._build_objects()
                            if obj.state == LitterObject.STATE_CONFIRMED]
        return response

    def _on_refine(self, request, response):
        objects = self._build_objects()
        if 1 <= request.id <= len(objects):
            obj = objects[request.id - 1]
            if obj.state in (LitterObject.STATE_CONFIRMED, LitterObject.STATE_TARGETED):
                response.object = obj
                response.success = True
                return response
        response.message = f"No eligible scene object with id {request.id}"
        return response

    def _on_set_state(self, request, response):
        if request.id not in self._states:
            response.message = f"No scene object with id {request.id}"
        elif not LitterObject.STATE_SEEN <= request.state <= LitterObject.STATE_FAILED:
            response.message = f"Unknown litter state {request.state}"
        else:
            self._states[request.id] = request.state
            response.success = True
        return response


def main(args=None):
    rclpy.init(args=args)
    node = GroundTruthStubNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
