#!/usr/bin/env bash
set -euo pipefail

SCRIPT="${1:-main.py}"
DATASET="${2:-mnist_16.csv}"
EPOCHS="${3:-5}"
LIMIT="${4:-1000}"

if [[ ! -f "$SCRIPT" || ! -f "$DATASET" ]]; then
    echo "Python-Script oder Dataset nicht gefunden!"
    exit 1
fi

for ((epoch=1; epoch<=EPOCHS; epoch++)); do

    echo "Epoch $epoch/$EPOCHS"

    count=0

    while IFS=',' read -r -a fields; do

        [[ ${#fields[@]} -eq 257 ]] || {
            echo "Ungültige CSV-Zeile!"
            exit 1
        }

        label="${fields[0]}"
        pixels=("${fields[@]:1}")

        python3 "$SCRIPT" \
            --train \
            --picture "${pixels[@]}" \
            --label "$label" \
            --noOut

        ((count+=1))

        if (( count % 100 == 0 )); then
            echo "Trainiert: $count / $LIMIT"
        fi

    done < <(tail -n +2 "$DATASET" | shuf -n "$LIMIT")

done

echo "Training abgeschlossen!"
