#!/bin/bash
# Phase 13: Project Intent Scale-Up (25M Ablations)
# Runs natively on the Learnt-Intent-LLM repository codebase

echo "Starting Phase 13: 25M ISO Scale-Up Ablations..."

python3 scripts/train_ablation.py --variant iso_baseline --scale 25M_ISO --data data/fineweb-edu/shard_0.npy
python3 scripts/train_ablation.py --variant iso_intent --scale 25M_ISO --data data/fineweb-edu/shard_0.npy
python3 scripts/train_ablation.py --variant iso_conv --scale 25M_ISO --data data/fineweb-edu/shard_0.npy
python3 scripts/train_ablation.py --variant iso_intent_conv --scale 25M_ISO --data data/fineweb-edu/shard_0.npy

echo "Phase 13 Complete!"
