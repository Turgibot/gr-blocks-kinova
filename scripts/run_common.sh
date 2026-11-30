# Shared by run_sim.sh and run_real.sh (sourced, not run). Sets keys of gr_blocks.json, rebuilds, starts
# gr_blocks.launch.py in the background (its output goes to a log file), waits until MoveIt and the arm's controller
# are up, then runs the experiment in this terminal. Leaving the experiment (Esc) or Ctrl+C stops the launch.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WS=$(cd "$REPO/../.." && pwd)  # ~/kinova-dev/ros_ws
JSON=$REPO/gr_blocks/config/gr_blocks.json
INSTALLED_JSON=$WS/install/gr_blocks_ros/share/gr_blocks_ros/config/gr_blocks.json
LOG_DIR=${LOG_DIR:-/tmp/gr_blocks_logs}
READY_TIMEOUT=240  # s, launch start-up (Gazebo + controllers + move_group)

# set_json key=value ...: replace the value of each top-level key in the source json (the file keeps its layout)
set_json() {
    python3 - "$JSON" "$@" <<'EOF'
import re, sys
path, pairs = sys.argv[1], sys.argv[2:]
text = open(path).read()
for pair in pairs:
    key, value = pair.split("=", 1)
    text, n = re.subn(rf'^(\s*"{key}":\s*)[^,\n]+', lambda m: m.group(1) + value, text, count=1, flags=re.M)
    if n != 1:
        sys.exit(f"gr_blocks.json has no key {key!r}")
open(path, "w").write(text)
EOF
}

build_and_source() {
    source /opt/ros/jazzy/setup.bash
    (cd "$WS" && colcon build --packages-select gr_blocks_ros --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3) || exit 1
    source "$WS/install/setup.bash"
    cp "$JSON" "$INSTALLED_JSON"  # the launch reads the installed copy; a rebuild does not always refresh it
    export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-78} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
}

stop_launch() {
    [ -n "$LAUNCH_PID" ] || return
    echo "stopping the launch ..."
    kill -INT -- -"$LAUNCH_PID" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.5; done
    kill -9 -- -"$LAUNCH_PID" 2>/dev/null
    LAUNCH_PID=
}

# start_launch <label>: gr_blocks.launch.py in the background, then wait for /move_action and an active
# joint_trajectory_controller
start_launch() {
    mkdir -p "$LOG_DIR"
    LOG=$LOG_DIR/$1_$(date +%Y%m%d_%H%M%S).log
    trap stop_launch EXIT
    trap 'exit 130' INT TERM
    setsid ros2 launch gr_blocks_ros gr_blocks.launch.py > "$LOG" 2>&1 &
    LAUNCH_PID=$!
    echo "launch started, output in $LOG"
    local start=$SECONDS
    until ros2 action list 2>/dev/null | grep -q '^/move_action$' &&
          ros2 control list_controllers 2>/dev/null | grep -q 'joint_trajectory_controller.*active'; do
        if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
            echo "the launch exited; last lines of $LOG:"; tail -20 "$LOG"; exit 1
        fi
        if (( SECONDS - start > READY_TIMEOUT )); then
            echo "not ready after $READY_TIMEOUT s; last lines of $LOG:"; tail -20 "$LOG"; exit 1
        fi
        sleep 2
    done
    echo "ready after $((SECONDS - start)) s"
}

run_experiment() {
    python3 -m gr_blocks_ros.experiment
}
