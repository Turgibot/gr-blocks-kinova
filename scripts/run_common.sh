# Shared by run_sim.sh, run_real.sh, run_demo.sh and run_calibrate.sh (sourced, not run).
#
# An experiment is a folder gr_blocks/gr_blocks_ros/experiments/<name>/ (experiment.py, experiment.json with only the values it changes). A
# run resolves gr_blocks/config/gr_blocks.json + the experiment's json + the run's overrides into one config file in
# its own run folder ($LOG_DIR/<label>_<time>/resolved.json); the launch and the experiment both read that file, and
# the launch's generated files (world, textures) go next to it. No source file is changed.
#
# Then: rebuild, start gr_blocks.launch.py in the background (its output in the run folder), wait until MoveIt and the
# arm's controller are up, run the experiment in this terminal. Leaving it (Esc) or Ctrl+C stops the launch.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WS=$(cd "$REPO/../.." && pwd)  # ~/kinova-dev/ros_ws
JSON=$REPO/gr_blocks/config/gr_blocks.json  # the parent config (every key, its default)
LOG_DIR=${LOG_DIR:-/tmp/gr_blocks_logs}
READY_TIMEOUT=240  # s, launch start-up (Gazebo + controllers + move_group)
EXP_DIR=
OVERRIDES=()

# parse_args DEFAULT_EXPERIMENT "$@": the first argument names the experiment (a folder, or a name under gr_blocks/gr_blocks_ros/experiments/)
# unless it is key=value; the rest are overrides (key=value, dotted keys for nested values). Sets EXP_DIR, OVERRIDES.
parse_args() {
    local default=$1; shift
    local name=$default
    if [ $# -gt 0 ] && [[ "$1" != *=* ]]; then name=$1; shift; fi
    if [ -n "$name" ]; then
        if [ -d "$name" ]; then EXP_DIR=$(cd "$name" && pwd)
        elif [ -d "$REPO/gr_blocks/gr_blocks_ros/experiments/$name" ]; then EXP_DIR=$REPO/gr_blocks/gr_blocks_ros/experiments/$name
        else echo "no experiment folder $name (nor $REPO/gr_blocks/gr_blocks_ros/experiments/$name)"; exit 1; fi
    fi
    OVERRIDES=("$@")
}

build_and_source() {
    source /opt/ros/jazzy/setup.bash
    (cd "$WS" && colcon build --packages-select gr_blocks_ros --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3) || exit 1
    source "$WS/install/setup.bash"
    export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-78} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
}

# resolve_config LABEL key=value ...: the run folder and its resolved config (the script's values, then the user's
# overrides). Sets RUN_DIR and CONFIG.
resolve_config() {
    local label=$1; shift
    RUN_DIR=$LOG_DIR/${label}_$(date +%Y%m%d_%H%M%S)
    CONFIG=$RUN_DIR/resolved.json
    mkdir -p "$RUN_DIR"
    python3 -m gr_blocks_ros.config --parent "$JSON" ${EXP_DIR:+--experiment "$EXP_DIR"} "$@" "${OVERRIDES[@]}" \
        --out "$CONFIG" > /dev/null || exit 1
    echo "experiment: ${EXP_DIR:-none (the base Experiment)}; config: $CONFIG"
}

stop_launch() {
    [ -n "$LAUNCH_PID" ] || return
    echo "stopping the launch ..."
    kill -INT -- -"$LAUNCH_PID" 2>/dev/null
    for _ in $(seq 20); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.5; done
    kill -9 -- -"$LAUNCH_PID" 2>/dev/null
    LAUNCH_PID=
}

# start_launch: gr_blocks.launch.py with the run's config in the background, then wait for /move_action and an active
# joint_trajectory_controller
start_launch() {
    LOG=$RUN_DIR/launch.log
    trap stop_launch EXIT
    trap 'exit 130' INT TERM
    setsid ros2 launch gr_blocks_ros gr_blocks.launch.py config:="$CONFIG" > "$LOG" 2>&1 &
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
    python3 -m gr_blocks_ros.experiments.experiment --config "$CONFIG"
}
