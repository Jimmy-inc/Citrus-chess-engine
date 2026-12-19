#!/bin/bash
# fetch_evals.sh - stream the Lichess evaluation database and keep only the
# positions not already in evals_d22.bin (fingerprints in --exclude), without
# ever storing the 22 GB download. If the connection drops, the next try
# resumes: extract_evals.py --resume truncates the output to its last
# checkpoint and skips the lines already read.
#
#   sbatch -p general --mem=6G -c 2 --time=36:00:00 -o logs/fetch_evals.out fetch_evals.sh
set -o pipefail
cd ~/chessbot
URL=https://database.lichess.org/lichess_db_eval.jsonl.zst
for try in 1 2 3 4 5 6; do
    echo "=== try $try, $(date)"
    if curl -sfL "$URL" | ./.venv/bin/python -u extract_evals.py - data/evals_new.bin \
            --min-depth 22 --exclude data/evals_d22.hash.npy --resume; then
        echo "=== complete, $(date)"
        exit 0
    fi
    echo "=== stream broke (curl or python failed), retrying in 60 s"
    sleep 60
done
echo "=== giving up after 6 tries"
exit 1
