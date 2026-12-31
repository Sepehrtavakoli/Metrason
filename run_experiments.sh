#!/usr/bin/env bash
# Trains the learned evaluation function and runs all experiments (about 10 minutes).
set -e
python3 -m learning.train_eval_model --games 3000 --widths 7 9 11 --out models/linear_eval.json
python3 -m evaluation.run_evaluation --pairs 100 --boards small
python3 -m evaluation.run_evaluation --pairs 40  --boards original
python3 -m evaluation.run_evaluation --pairs 15  --boards proposed
