#!/bin/zsh
# Sequential compute queue for stage f05 (primary runs B=2000, sensitivity reruns B=500). Logs in logs/.
cd "$(dirname "$0")/.."
PY=../../../.venv/bin/python
run() { echo "== $(date -u +%FT%TZ) start $*" >> logs/f05_queue.log; $PY scripts/f05_compute.py "$@" > logs/f05_$(echo $* | tr ' -' '__').log 2>&1; echo "== $(date -u +%FT%TZ) exit $? $*" >> logs/f05_queue.log; }
run --cohort paired --variant primary
run --cohort paired --beta raw --variant primary
run --cohort monocyte --variant primary
for v in no_oldest quadratic adjusted batch_rows samesample; do run --cohort paired --variant $v --nboot 500; done
for v in no_oldest quadratic adjusted batch_chip; do run --cohort monocyte --variant $v --nboot 500; done
# re-run after the A5 fix (rare race/gender/site levels pooled)
[ -f results/paired_normalized_adjusted/info.json ] || run --cohort paired --variant adjusted --nboot 500
[ -f results/paired_normalized_samesample/info.json ] || run --cohort paired --variant samesample --nboot 500
