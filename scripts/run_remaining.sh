#!/bin/bash
# Runs after the Niblack extension finishes. Order follows TUNING_PROTOCOL.md.
set -e
cd "$(dirname "$0")/.."
while pgrep -f tune_niblack_ext.py >/dev/null; do sleep 30; done
test -f results/dev_tuning/scores_niblack_ext.csv.gz
python3 scripts/select_params.py > results/select_final.log 2>&1        # already frozen; re-run is identical
cp configs/frozen.yaml results/frozen_at_test_time.yaml
# DIBCO 2017 test (1 core) and SD7K dev tuning (1 core) in parallel
python3 scripts/run_test_dibco.py > results/test_dibco2017.log 2>&1 &
P1=$!
python3 scripts/run_sd7k.py --subset dev --workers 1 > results/sd7k_dev.log 2>&1
wait $P1
python3 scripts/run_sd7k.py --subset select > results/sd7k_select.log 2>&1
cp configs/frozen_sd7k.yaml results/frozen_sd7k_at_test_time.yaml
python3 scripts/run_sd7k.py --subset test --workers 2 > results/sd7k_test.log 2>&1
echo ALL_DONE > results/remaining.done
