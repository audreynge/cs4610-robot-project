# Robot notes: Clean Sweep on the Stretch 3 (stretch-se3-3134)

What works on the real robot, how to run it, the settings tuned on it, and every problem hit so
far with its fix. Code details are in `src/clean_sweep_manipulation/README.md`; build and test
instructions in `AGENTS.md`.

**Status (2026-12-04):** the full perception pick works on 3134: find the litter, drive to it,
line up, center with the wrist camera, grab, lift, and drop it into the tray on the robot's base.
The latest drop fix (re-squeezing before the wrist turns) hasn't been confirmed on the robot yet.

The demo command, from the repo root on the robot:

```bash
git pull
CLEAN_SWEEP_DEX_WRIST=1 ./run.sh --manipulation 2>&1 | tee robot_logs/pickN.log
```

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

The head camera on 3134 has no calibrated URDF: `python3 tools/floor_height.py` (from the repo root, after `source install/setup.bash`) measured the floor
+1 cm at 0.5 m and +3 cm at 1 m, within the on-floor check's 5 cm. 3061 (the other robot) has
the standard gripper: run it without `CLEAN_SWEEP_DEX_WRIST=1` (side grasp).
