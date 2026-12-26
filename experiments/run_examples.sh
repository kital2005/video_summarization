#!/usr/bin/env bash
# bash experiments/run_examples.sh [dataset]
set -e
DS=${1:-tvsum}

python main.py dataset=$DS model=baseline seed=42
python main.py dataset=$DS model=baseline model.hidden_dim=128 seed=42
python main.py dataset=$DS model=baseline train.lr=0.0005 train.epochs=50 train.batch_size=4 seed=42
python main.py dataset=$DS model=mlp seed=42
python main.py --multirun dataset=$DS model=baseline \
  train.lr=0.0001,0.0005,0.001 model.hidden_dim=128,256
