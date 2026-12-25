#!/bin/sh
# Downloads the four public message sets from their own places into data/public. Their licences are in data/README.md.
set -e
cd "$(dirname "$0")/data"; mkdir -p public/clinc150 public/banking77 public/hinglish_top public/massive
get() { curl -fL --retry 3 -o "$2" "$1"; }
get https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json public/clinc150/data_full.json
get https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv public/banking77/train.csv
for part in train validation test; do
  get "https://raw.githubusercontent.com/google-research-datasets/Hinglish-TOP-Dataset/main/Dataset/Human%20Annotated%20Data/$part.tsv" "public/hinglish_top/$part.tsv"
done
get https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz public/massive.tar.gz
tar -xzf public/massive.tar.gz -C public/massive && rm public/massive.tar.gz
