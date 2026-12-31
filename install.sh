#!/usr/bin/env bash
# Creates a virtual environment and installs the (only) dependency: numpy.
set -e
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "Done. Activate with:  source .venv/bin/activate"
