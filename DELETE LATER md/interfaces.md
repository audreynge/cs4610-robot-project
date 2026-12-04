# `src/clean_sweep_interfaces`: shared messages and services

[← back to index](README.md)

An `ament_cmake` package (`rosidl_generate_interfaces`) that defines the contract between
perception, manipulation, navigation and the state machine. It depends on `geometry_msgs` and
`std_msgs`.

## Files

| File | Purpose |
|---|---|
| `CMakeLists.txt` | Generates all 2 messages and 5 services listed below |
| `package.xml` | Format 3, MIT license, member of `rosidl_interface_packages` |
| `msg/LitterObject.msg` | One piece of litter |
| `msg/LitterObjectArray.msg` | `std_msgs/Header header` and `LitterObject[] objects` |
| `srv/DetectLitter.srv` | Get the current list of objects |
| `srv/ScanForLitter.srv` | Sweep the head and return confirmed objects |
| `srv/RefineLitter.srv` | Re-estimate one object up close |
| `srv/SetLitterState.srv` | Change one object's lifecycle state |
| `srv/VerifyPickup.srv` | Check that an object is gone after a grasp |

## `LitterObject.msg`

| Field | Type | Meaning |
|---|---|---|
| `id` | `uint32` | Stays the same across updates of the same physical object (0 in raw per-frame detections) |
| `label` | `string` | `bottle`, `can`, `cup`, `paper` or `other` |
| `label_confidence` | `float32` | Classifier confidence, 0 to 1 |
| `detection_confidence` | `float32` | Detector confidence, 0 to 1 |
| `bin` | `string` | `recycling` or `landfill` (from `config/bins.yaml`) |
| `position` | `geometry_msgs/PointStamped` | Object center, normally in the `map` frame |
| `width` | `float32` | Largest horizontal extent in m (use it for the gripper opening) |
| `height` | `float32` | Height above the floor in m |
| `depth_valid` | `bool` | False if the position came from the floor-plane fallback |
| `state` | `uint8` | One of the constants below |

State constants: `STATE_SEEN=0` (not yet trusted), `STATE_CONFIRMED=1` (seen enough times to act
on), `STATE_TARGETED=2` (the robot is going for it), `STATE_PICKED=3`, `STATE_FAILED=4`.

> Note: the message comment says `position` is the object's *center*. Perception sets `z` to half
> the object's height, while manipulation treats the point as the object's center *on the floor*
> and adds its own grasp height (`GRASP_HEIGHT_FRACTION`).

## Services

| Service | Request | Response |
|---|---|---|
| `DetectLitter` | (empty) | `LitterObject[] objects` |
| `ScanForLitter` | (empty) | `bool success`, `string message`, `LitterObject[] objects` (confirmed only) |
| `RefineLitter` | `uint32 id` | `bool success`, `string message`, `LitterObject object` |
| `SetLitterState` | `uint32 id`, `uint8 state` | `bool success`, `string message` |
| `VerifyPickup` | `uint32 id` | `bool picked_up`, `string message` |

The perception registry serves all five services (see [perception.md](perception.md)). The
ground-truth stub serves only `DetectLitter`.

After changing any of these files, rebuild the Docker image and check the nodes that use them.
The unit tests don't cover message definitions.
