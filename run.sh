#!/usr/bin/env bash
# One entry point for running and checking Clean Sweep.
#
#   ./run.sh --perception            live litter detection on this laptop's webcam
#   ./run.sh --test                  every test suite (no ROS or robot needed)
#   ./run.sh --all                   --test, then --perception
#   ./run.sh --manipulation [mode]   on the robot: pick (default), joints, calibrate, mission, or
#                                    preflight (start and check everything a pick needs; no motion)
#   ./run.sh --manipulation pick 5   pick up to 5 objects in a row: tray drop and reset after each
#   ./run.sh --cameras              on the robot: build, start everything, open rqt_image_view
#
# Options after --perception go to the webcam demo, e.g. `./run.sh --perception --camera 1`.
# Options after the manipulation mode are ROS parameters, e.g.
# `./run.sh --manipulation pick -p x:=0.0 -p y:=-0.55 -p width:=0.066 -p height:=0.12`.
# Override the models with DETECTOR=... CLASSIFIER=... ./run.sh --perception
#
# Adding a subsystem (e.g. --navigation): write a run_<name> function and add it to the case below.
set -euo pipefail
cd "$(dirname "$0")"

DETECTOR="${DETECTOR:-src/clean_sweep_perception/models/detector.pt}"
CLASSIFIER="${CLASSIFIER:-src/clean_sweep_perception/models/classifier.pt}"

usage() { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; }

need_uv() {
  command -v uv >/dev/null || { echo "uv is not installed: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
}

run_test() {
  if ! command -v uv >/dev/null; then
    # The robot has no uv: use its own pytest (its numpy and OpenCV come with ROS).
    # -p no:anyio: a pip-installed anyio plugin there breaks the system pytest at startup.
    echo "== uv not installed: running the perception and manipulation tests with python3 -m pytest"
    echo "== perception tests"
    PYTHONPATH=src/clean_sweep_perception python3 -m pytest -q -p no:anyio src/clean_sweep_perception/test
    echo "== manipulation tests"
    PYTHONPATH=src/clean_sweep_manipulation python3 -m pytest -q -p no:anyio src/clean_sweep_manipulation/test
    echo "== training tests skipped (they need uv)"
    return
  fi
  echo "== perception tests"
  uv run --with pytest --with pyyaml --with numpy --with opencv-python-headless \
    env PYTHONPATH=src/clean_sweep_perception pytest -q src/clean_sweep_perception/test
  echo "== manipulation tests"
  uv run --with pytest --with numpy \
    env PYTHONPATH=src/clean_sweep_manipulation pytest -q src/clean_sweep_manipulation/test
  echo "== training tests"
  (cd training && uv run --group dev pytest -q)
}

run_perception() {
  need_uv
  for model in "$DETECTOR" "$CLASSIFIER"; do
    if [ ! -e "$model" ]; then
      echo "Model not found: $model" >&2
      echo "Set DETECTOR=... CLASSIFIER=... to a .pt file, or restore the bundled ones with git." >&2
      exit 1
    fi
  done
  echo "== perception webcam demo (press q in the window to quit)"
  uv run --with ultralytics --with pyyaml env PYTHONPATH=src/clean_sweep_perception \
    python -m clean_sweep_perception.webcam_demo --detector "$DETECTOR" --classifier "$CLASSIFIER" \
    ${demo_args[@]+"${demo_args[@]}"}
}

# --- robot helpers -------------------------------------------------------------------------

started_pids=()
stop_started() {
  # Each was started in its own process group, so this also stops the nodes a launch file started.
  for pid in ${started_pids[@]+"${started_pids[@]}"}; do kill -TERM -- "-$pid" 2>/dev/null || true; done
}
trap stop_started EXIT

# Both ask the ros2 daemon, which build_and_source restarts so it doesn't list nodes from an
# earlier run. Not --no-daemon: a fresh process often finishes discovery before it sees
# anything, so the wrist camera's image topic looked missing and its checks were skipped.
node_running() { ros2 node list 2>/dev/null | grep -qx "/$1"; }
topic_exists() { ros2 topic list 2>/dev/null | grep -qx "$1"; }
# first_message <topic> <seconds> [field]: the first line of one message (or of one field of it)
# published within <seconds>, lowercased, or nothing. Proves something is publishing, which a
# listed topic doesn't. Only a successful echo counts: for a topic that doesn't exist yet,
# ros2 topic echo prints a WARNING on stdout and exits at once, so keep trying until the deadline.
first_message() {
  local end=$((SECONDS + $2)) out
  while [ "$SECONDS" -lt "$end" ]; do
    if out=$(timeout "$((end - SECONDS + 1))" \
               ros2 topic echo --once --no-arr "$1" ${3:+--field "$3"} 2>/dev/null); then
      out=$(grep -v -e '^---$' -e '^[[:space:]]*$' <<<"$out" | head -n 1)
      if [ -n "$out" ]; then echo "${out,,}"; return; fi
    fi
    sleep 1
  done
}

# start_unless_running <node name> <log name> <command...>: start it in the background, stop it on exit.
start_unless_running() {
  local node=$1 log=/tmp/clean_sweep_$2.log
  shift 2
  if node_running "$node"; then
    echo "== $node is already running"
    return
  fi
  echo "== starting $node (log: $log)"
  setsid "$@" > "$log" 2>&1 &  # own process group (the robot is Linux, which has setsid)
  started_pids+=($!)
  for _ in $(seq 1 30); do
    node_running "$node" && return
    sleep 1
  done
  echo "$node didn't start within 30 s. End of $log:" >&2
  tail -n 20 "$log" >&2
  exit 1
}

# start_camera <name> <image topic> <launch file>: launch a stretch_core camera unless its
# image topic already exists. Only warns if it doesn't come up (perception then sees nothing).
start_camera() {
  local name=$1 topic=$2 launch=$3 log=/tmp/clean_sweep_$1.log
  topic_exists "$topic" && return
  echo "== starting the $name (log: $log)"
  setsid ros2 launch stretch_core "$launch" > "$log" 2>&1 &
  started_pids+=($!)
  for _ in $(seq 1 30); do
    topic_exists "$topic" && return
    sleep 1
  done
  echo "WARNING: still no $topic after 30 s. End of $log:" >&2
  tail -n 20 "$log" >&2
}

# build_and_source: colcon build, then source the install (ROS setup scripts read unset variables).
build_and_source() {
  echo "== building the workspace"
  colcon build
  set +u; source install/setup.bash; set -u
  # The ros2 daemon caches the graph and keeps listing nodes after they exit: a dead
  # litter_registry from the previous run made this script skip starting perception, and
  # demo_pick failed with "litter/detect not available" (2026-12-04). Restart it, then give it
  # time to discover what really is running (tested: 3 s finds every wrist camera topic).
  ros2 daemon stop > /dev/null 2>&1 || true
  ros2 daemon start > /dev/null 2>&1 || true
  sleep 3
}

# start_driver: stretch_driver; broadcast_odom_tf because perception reports litter in odom,
# so base_link -> odom must exist.
start_driver() {
  if node_running stretch_driver; then
    echo "== reusing the running stretch_driver; if moves time out (error -4), restart it"
    # A driver started by hand (e.g. to clear the runstop) has broadcast_odom_tf off, so
    # perception logs "odom does not exist" and every head move times out.
    local tf
    tf=$(timeout 8 ros2 run tf2_ros tf2_echo odom base_link 2>&1 || true)
    if [[ $tf != *Translation* ]]; then
      echo "The running stretch_driver doesn't publish odom -> base_link (started without" >&2
      echo "broadcast_odom_tf:=True?). Stop it (Ctrl+C in its terminal) and run this again." >&2
      exit 1
    fi
  fi
  start_unless_running stretch_driver stretch_driver \
    ros2 launch stretch_core stretch_driver.launch.py mode:=position broadcast_odom_tf:=True
  # Unhomed, the lift and arm refuse every move (error -4 timeouts) while the head still works.
  # No answer is not "homed": pick20 (2026-12-04) asked before the new driver published,
  # carried on unhomed, and every arm move timed out. Keep asking until it answers.
  local homed
  homed=$(first_message /is_homed 30 data)
  if [ -z "$homed" ]; then
    echo "stretch_driver never published /is_homed (30 s), so homing can't be checked." >&2
    echo "End of /tmp/clean_sweep_stretch_driver.log:" >&2
    tail -n 20 /tmp/clean_sweep_stretch_driver.log >&2
    exit 1
  fi
  if [ "$homed" != true ]; then
    echo "The robot isn't homed, so the lift and arm won't move. Clear about 1 m around it and run" >&2
    echo "  stretch_robot_home.py" >&2
    echo "(with this script stopped), then run this again." >&2
    exit 1
  fi
}

# What each detector saw, about once a second (newest 100 per camera), for checking a run
# afterwards: robot_logs/frames/<date>_<time>/head and .../wrist (a folder per run, so a later
# run doesn't push out an earlier one's frames), named by Unix time like the logs.
FRAMES="$PWD/robot_logs/frames/$(date +%F_%H%M%S)"

# start_vision <output frame>: head camera plus perception (litter_registry).
start_vision() {
  start_camera camera /camera/color/image_raw d435i_high_resolution.launch.py
  start_unless_running litter_registry perception \
    ros2 launch clean_sweep_perception perception.launch.py ${PERCEPTION_ARGS:-output_frame:=$1} \
      save_frames_dir:="$FRAMES/head"
}

# Stretch 3 gripper camera (D405), started by stretch_core's d405_basic launch (camera name
# gripper_camera). Its color topic name varies with the realsense-ros version: see below.
WRIST_COLORS="/gripper_camera/color/image_rect_raw /gripper_camera/color/image_raw"
WRIST_DEPTH=/gripper_camera/aligned_depth_to_color/image_raw
WRIST_INFO=/gripper_camera/color/camera_info
# Same as TRAJECTORY_ACTION in clean_sweep_manipulation/config.py.
C_TRAJECTORY_ACTION=/stretch_controller/follow_joint_trajectory
WRIST_COLOR=""   # whichever of WRIST_COLORS the camera publishes, set by run_manipulation

# check_ready: everything a perception pick needs, checked by asking for a live message (a
# topic can be listed with nothing publishing on it). Prints a table; returns 1 if anything
# is missing. Each line was a real failure on 2026-12-04.
check_ready() {
  local missing=0 services actions
  ready_line() {   # <what> <1 if ok> <what to do if not>
    if [ "$2" = 1 ]; then
      printf '   ok       %s\n' "$1"
    else
      printf '   MISSING  %s: %s\n' "$1" "$3" >&2
      missing=1
    fi
  }
  has() { [ -n "$1" ] && echo 1 || echo 0; }
  echo "== checking everything the pick needs"
  actions=$(ros2 action list 2>/dev/null || true)
  ready_line "stretch_driver" "$(grep -qx "$C_TRAJECTORY_ACTION" <<<"$actions" && echo 1 || echo 0)" \
    "no $C_TRAJECTORY_ACTION; see /tmp/clean_sweep_stretch_driver.log"
  ready_line "robot homed" "$([ "$(first_message /is_homed 5 data)" = true ] && echo 1 || echo 0)" \
    "run stretch_robot_home.py (area clear, this script stopped)"
  ready_line "runstop released" "$([ "$(first_message /is_runstopped 5 data)" = false ] && echo 1 || echo 0)" \
    "hold the head button ~2 s"
  ready_line "head camera images" "$(has "$(first_message /camera/color/image_raw 10 header.frame_id)")" \
    "check lsusb lists two RealSense cameras (reseat the head camera's USB cable); see /tmp/clean_sweep_camera.log"
  services=$(ros2 service list 2>/dev/null || true)
  ready_line "perception services" \
    "$(grep -qx /litter/detect <<<"$services" && grep -qx /litter/refine <<<"$services" \
       && grep -qx /litter/scan <<<"$services" && echo 1 || echo 0)" \
    "litter/detect, refine or scan missing; see /tmp/clean_sweep_perception.log"
  if [ "${CLEAN_SWEEP_DEX_WRIST:-0}" = 1 ]; then
    ready_line "wrist camera images" \
      "$([ -n "$WRIST_COLOR" ] && has "$(first_message "$WRIST_COLOR" 10 header.frame_id)" || echo 0)" \
      "see /tmp/clean_sweep_wrist_camera.log"
    # The detector is slow on its first frames (model loading), so give it longer.
    ready_line "wrist detector output" \
      "$(has "$(first_message /wrist/litter/detections 30 header.frame_id)")" \
      "nothing on /wrist/litter/detections; see /tmp/clean_sweep_wrist_detector.log"
  fi
  return "$missing"
}

run_manipulation() {
  if ! command -v ros2 >/dev/null; then
    echo "--manipulation runs on the robot: it needs ROS 2 and stretch_driver." >&2
    echo "On a Mac, build and test in Docker instead (docker/README.md)." >&2
    exit 1
  fi
  local script args=(${manip_args[@]+"${manip_args[@]}"})
  case "$manip_mode" in
    pick) script=demo_pick ;;
    mission) script=mission ;;
    joints) script=demo_arm_gripper ;;
    calibrate) script=calibrate_gripper ;;
    preflight) script="" ;;   # start and check everything a pick needs, then stop
  esac

  build_and_source
  # Print the demo's output (and its y/N prompts) right away, even when piped into tee.
  export PYTHONUNBUFFERED=1

  start_driver

  if [ "$manip_mode" = mission ] || [ "$manip_mode" = preflight ] \
     || { [ "$manip_mode" = pick ] && [ ${#args[@]} -eq 0 ]; }; then
    # No coordinates given: pick the nearest litter that perception has confirmed.
    # No map on the robot: track litter in odom (survives the base turning to line up).
    local output_frame=odom
    if [ "$manip_mode" = mission ]; then
      output_frame=map
    else
      args=(-p source:=perception)
    fi
    start_vision "$output_frame"

    if [ "${CLEAN_SWEEP_DEX_WRIST:-0}" = 1 ]; then
      # Second detector on the wrist camera, in base_link: the top grasp centers with it
      # and checks the object left the floor. No classifier: the label isn't needed there.
      start_camera wrist_camera "$WRIST_INFO" d405_basic.launch.py
      local color="" topic
      for topic in $WRIST_COLORS; do
        topic_exists "$topic" && { color=$topic; break; }
      done
      WRIST_COLOR=$color
      if [ -z "$color" ]; then
        # check_ready below reports it and stops: the top grasp needs this camera.
        echo "WARNING: no wrist camera image topic ($WRIST_COLORS); see /tmp/clean_sweep_wrist_camera.log" >&2
      else
        local models
        models=$(ros2 pkg prefix clean_sweep_perception)/share/clean_sweep_perception/models
        start_unless_running wrist/litter_detector wrist_detector \
          ros2 run clean_sweep_perception litter_detector --ros-args -r __ns:=/wrist \
            -p color_topic:="$color" -p depth_topic:="$WRIST_DEPTH" -p info_topic:="$WRIST_INFO" \
            -p output_frame:=base_link -p image_rotation:=none -p top_down:=true -p min_depth:=0.07 \
            -p use_depth_blobs:=true -p save_frames_dir:="$FRAMES/wrist" -p save_depth:=true \
            -p detector_model:="$models/detector_int8_openvino_model"
      fi
    fi

    # Everything above only warns; this stops the run if a piece the pick needs is missing,
    # instead of picking half-blind (e.g. without the head or wrist camera).
    if ! check_ready; then
      if [ "${CLEAN_SWEEP_FORCE:-0}" = 1 ]; then
        echo "== CLEAN_SWEEP_FORCE=1: running anyway"
      else
        echo "Not starting: fix what's MISSING above (or run anyway with CLEAN_SWEEP_FORCE=1)." >&2
        exit 1
      fi
    fi
  fi
  if [ "$manip_mode" = preflight ]; then
    echo "== preflight: everything is ready (nothing moved)"
    return
  fi

  if [ -n "$manip_count" ]; then args+=(-p count:="$manip_count"); fi
  echo "== manipulation: $script"
  ros2 run clean_sweep_manipulation "$script" ${args[@]+--ros-args "${args[@]}"}
}

run_cameras() {
  command -v ros2 >/dev/null || { echo "--cameras runs on the robot: it needs ROS 2 and stretch_driver." >&2; exit 1; }
  build_and_source
  start_driver
  start_vision odom
  start_camera wrist_camera "$WRIST_INFO" d405_basic.launch.py
  echo "== waiting for /litter/debug_image"
  for _ in $(seq 1 60); do topic_exists /litter/debug_image && break; sleep 1; done
  topic_exists /litter/debug_image || echo "WARNING: /litter/debug_image never appeared; see /tmp/clean_sweep_perception.log" >&2
  echo "== rqt_image_view: pick litter/debug_image, /camera/color/image_raw or the /gripper_camera/color/... topic. Close the window to stop everything."
  ros2 run rqt_image_view rqt_image_view
}

# --- arguments -----------------------------------------------------------------------------

steps=()
demo_args=()
manip_mode=pick
manip_args=()
manip_count=""
current=""
for arg in "$@"; do
  case "$arg" in
    --perception) steps+=(perception); current=perception ;;
    --test) steps+=(test); current="" ;;
    --all) steps+=(test perception); current=perception ;;
    --manipulation) steps+=(manipulation); current=manipulation ;;
    --cameras) steps+=(cameras); current=cameras ;;
    -h|--help) usage; exit 0 ;;
    *)
      if [ "$current" = manipulation ]; then
        case "$arg" in
          pick|joints|calibrate|mission|preflight) manip_mode=$arg ;;
          [1-9]|[1-9][0-9]) manip_count=$arg ;;   # `pick 5`: how many objects in a row
          *) manip_args+=("$arg") ;;
        esac
      else
        demo_args+=("$arg")
      fi ;;
  esac
done
if [ ${#steps[@]} -eq 0 ]; then usage; exit 1; fi

for step in "${steps[@]}"; do "run_$step"; done
