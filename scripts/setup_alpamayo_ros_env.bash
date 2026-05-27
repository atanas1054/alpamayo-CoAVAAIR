#!/usr/bin/env bash
# Source this file to enter the Alpamayo ROS runtime environment.

export ALPAMAYO_AUTOWARE_ROOT="${ALPAMAYO_AUTOWARE_ROOT:-/home/atpo01/alpamayo-autoware}"

# Keep conda Python 3.12 off the front of PATH for ROS Humble and the Python 3.10 venv.
if [ "${HOME}" = "/root" ]; then
  export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/root/.local/bin"
else
  export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${HOME}/.local/bin:/root/.local/bin"
fi

if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi

if [ -f "${ALPAMAYO_AUTOWARE_ROOT}/a1_5_venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${ALPAMAYO_AUTOWARE_ROOT}/a1_5_venv/bin/activate"
fi

if [ -f "${ALPAMAYO_AUTOWARE_ROOT}/install/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "${ALPAMAYO_AUTOWARE_ROOT}/install/setup.bash"
fi
