#!/usr/bin/env bash
set -e
mkdir -p data
[ -f data/train.csv ] || curl -L -o data/train.csv https://raw.githubusercontent.com/mhjabreel/CharCNN_Keras/master/data/ag_news_csv/train.csv
pip install -r requirements.txt && playwright install chromium
python run_audit.py
RECS=content_explore OUT=logs_explore.json python run_audit.py
python mine.py logs.json 200
RECS=content RESET_AT=12 OUT=logs_reset.json python run_audit.py
python extra_dsa.py logs_reset.json
python risk_labels.py
