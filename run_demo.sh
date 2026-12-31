#!/usr/bin/env bash
# Human (orange) vs Alpha-Beta (pink). Pass extra args, e.g.:  ./run_demo.sh --p1 alphabeta --p2 greedy --watch
set -e
python3 -m demo.play_demo "$@"
