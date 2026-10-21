#!/bin/bash
# usage: gm.sh tag file params months...   -> DUMP to scratch cal/tag_month.npy
tag=$1; f=$2; p=$3; shift 3
for m in "$@"; do PARAMS="$p" DUMP=$CAL/${tag}_$m.npy timeout 4000 python3 research/gate2.py $f perm 24 $m; done
