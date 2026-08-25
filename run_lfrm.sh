#!/bin/bash
cd "$(dirname "$0")"
PY=/Users/unelma/miniforge3/bin/python3
export LFRM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p lfrm_out
for a in lfrm static lfrm_h1 lfrm_notsk; do
  $PY claude_code_lfrm.py train "$a" > "lfrm_out/${a}.log" 2>&1 &
done
wait
echo "ALL ARMS DONE"
