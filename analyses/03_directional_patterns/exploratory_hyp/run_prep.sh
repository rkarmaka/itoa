#!/bin/zsh
cd ${ITOA_HYP_CACHE_DIR:-validation_outputs/hyp_cache}
export ITOA_REPO_ROOT=${ITOA_REPO_ROOT:-$(pwd)}
PY=${PYTHON:-python3}
while read -r study pop; do
  [ -z "$study" ] && continue
  if [ -f "mat/${study}__${pop}.npz" ]; then echo "skip $study $pop"; continue; fi
  echo "=== $study $pop ==="
  $PY prep.py "$study" "$pop" mat > "logs_prep/${study}__${pop}.log" 2>&1 \
    && tail -1 "logs_prep/${study}__${pop}.log" \
    || echo "FAILED $study $pop"
done < jobs.txt
echo "ALL PREP DONE"
