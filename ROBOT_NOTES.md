# Robot notes: Clean Sweep on the Stretch 3 (stretch-se3-3134)

What works on the real robot, how to run it, the settings tuned on it, and every problem hit so
far with its fix. Code details are in `src/clean_sweep_manipulation/README.md`; build and test
instructions in `AGENTS.md`.

**Status (2026-12-04):** the full perception pick works on 3134: find the litter, drive to it,
line up, center with the wrist camera, grab, lift, and drop it into the tray on the robot's base.
The latest drop fix (re-squeezing before the wrist turns) hasn't been confirmed on the robot yet.
pick24 (16:05): startup checks, wrist centering and grasp all worked; the tray drop hit wrist
Dynamixel errors (see the table).

The demo command, from the repo root on the robot:

```bash
git pull
CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation 2>&1 | tee robot_logs/pickN.log
```

To pick several objects in a row (tray drop and reset after each, until none are left), add a
count: `CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation pick 3 2>&1 | tee robot_logs/pickN.log`.

Before a run, or when something seems off, check everything without moving the robot:
`CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation preflight`. A pick runs the same checks itself
and stops if anything is MISSING (driver, homing, run-stop, head and wrist camera images,
perception services, wrist detector); `CLEAN_SWEEP_FORCE=1` runs anyway.
`./run.sh --test` works on the robot too (it falls back to `python3 -m pytest` without uv).

After a successful pick it asks `Drop it in the tray? [y/N]`. Keep a hand on the run-stop for
the first few runs. Head and wrist camera snapshots (what each detector saw, about once a second)
go to `robot_logs/frames/<date>_<time>/{head,wrist}`, named by Unix time like the log lines.

## Settings that matter (environment variables, defaults tuned on 3134)

| Variable | Default | What it does |
|---|---|---|
| `CLEAN_SWEEP_DEX_WRIST` | `0` | **Set to 1 on 3134.** Top grasp with the wrist camera |
| `CLEAN_SWEEP_WRIST_CENTER_PASSES` | `3` | Wrist-camera look-and-correct passes; 1 missed, 3 picks |
| `CLEAN_SWEEP_GRASP_OUT` | `0.015` | Real fingertips vs TF's grasp center, out along the arm (m). Raise it if the fingers land on the can's far edge, lower it for the near edge |
| `CLEAN_SWEEP_GRASP_FORWARD` | `0` | Same, toward the robot's front (m) |
| `CLEAN_SWEEP_TRAY_LIFT` | `0.40` | Lift height to open at over the tray. Lower (0.37) if the can bounces out, higher (0.43) if the gripper nears the tray bottom |
| `CLEAN_SWEEP_TRAY_YAW` / `CLEAN_SWEEP_TRAY_PITCH` | `3.14` / `-1.0` | Wrist turned toward the mast and tilted up so the can swings in over the tray |
| `CLEAN_SWEEP_AIM_FORWARD` / `CLEAN_SWEEP_AIM_OUT` | `0` | Old stopgap correction to perception's estimate; not needed now |

Grasp check on 3134: closed on nothing the finger reads about -0.084; on a can -0.067 to -0.070.
A finger that stops 0.007 or more short of empty counts as holding (`sure_holding_gap`), because a
light can barely loads the squeeze effort. An unconfirmed grasp is retried (re-measure, reopen
out over the object); only the last try asks you.

## Problems hit on the robot and what fixed them

| Symptom | Cause | Fix |
|---|---|---|
| Lift/arm moves time out (error -4), head works | Robot not homed (needed after every power-on) | `stretch_robot_home.py`, area clear. `run.sh` now stops and says so |
| `Cannot execute goals while in mode=runstopped` | Run-stop on | Hold the head button ~2 s, or `ros2 service call /runstop std_srvs/srv/SetBool "{data: false}"` while the driver runs |
| `follow_joint_trajectory not available` / `Robot startup failed` | stretch_driver crashed at startup; see `/tmp/clean_sweep_stretch_driver.log` | Often a wrist motor (below), or a leftover driver: `pkill -f stretch_driver` |
| `Ping failed` / `Dynamixel communication error ... eoa_wrist_dw3_tool_sg3`; gripper springs open, wrist moves time out | Wrist motor chain losing contact (after the gripper hit the base and was pressed into the tray) | `stretch_robot_dynamixel_reboot.py`, power cycle, re-seat the wrist cables; TA / Hello Robot support if it persists. `REx_dynamixel_id_scan.py /dev/hello-dynamixel-wrist` should list IDs 13-16 |
| Robot dies, no lights | Battery flat | Charge (12V AGM mode); `stretch_robot_battery_check.py` |
| Retract hits the base with `wrist_extension contact detected` | Wrist left turned in by an interrupted drop | Fixed: travel pose raises and straightens the wrist before retracting |
| Head refine says "no detections at all" | Head move failed (driver not finishing moves), so the object sat at the image edge | Restart the driver; check homing |
| Pick fails with a close or open "error -4" while holding the can; arm left out on the floor | Closing on an object never reaches "closed", and open 0.30 is past the driver's limit, so both time out | Fixed: a gripper timeout isn't a failure (the grasp check decides), and every pick ends in the carry pose (lift up, wrist straight, arm in, squeezing) |
| Retries after grabbing the can; the can is dropped and rolls away | A junk wrist-camera detection (depth blob) next to the held can read as "still on the floor"; the retry opened at the carry height | Fixed: fingers stopped well short of closed (`sure_holding_gap`) win over the camera; a retry puts a maybe-held object back down before opening |
| Clear bottle: arm goes down, then back up without closing ("wrist camera never saw the object", NOT_FOUND x3) | The wrist model never detects a clear bottle top-down. Depth only covers its label, a 3.3 cm blob, and the blob size filter rejected anything under half the head's width (0.101) | Fixed: the filter keeps only its upper bound (`WRIST_BLOB_SIZE_RATIO`) |
| Arizona can (23 oz, 6.8 x 19.5 cm) lying down is never targeted | Width is the longest side on the floor, so a lying can reads ~0.20 m: over the 0.15 `can`/`bottle` limit and the gripper's `max_open` | Fixed: limit 0.25; the top grasp checks the short side (`min(width, height)`), the side grasp still checks width. Not yet run on the robot |
| `litter/detect not available` although run.sh said perception was running | The ros2 daemon kept listing a node from the previous run | Fixed: run.sh restarts the daemon at startup (not `--no-daemon`: that misses topics and skipped the wrist camera) |
| `still no /camera/color/image_raw`, camera log "d435 is NOT found" | Head camera dropped off USB (`lsusb` lists one RealSense; it was on a USB 2.1 port) | Reseat the head camera's USB cable; `lsusb` should list two RealSense cameras |
| Tray drop prints `released: False`; wrist moves time out; `Wrist single tap` in the driver log | The same wrist Dynamixel communication errors as above, while turning toward the mast | See the Dynamixel row; the can may well be in the tray, but the empty check never ran |

The head camera on 3134 has no calibrated URDF: `python3 tools/floor_height.py` (from the repo root, after `source install/setup.bash`) measured the floor
+1 cm at 0.5 m and +3 cm at 1 m, within the on-floor check's 5 cm. 3061 (the other robot) has
the standard gripper: run it without `CLEAN_SWEEP_DEX_WRIST=1` (side grasp).
