#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Embed the hidden test with a siglip2-pas checkpoint, in the gear image: writes OUTPUT/predictions.jsonl.
#   tools/embed.sh CHECKPOINT ANNOTATIONS IMAGES OUTPUT      (absolute paths; OUTPUT must not exist)
# From the environment:
#   EVAL_GEAR_IMAGE  the khai-pytorch image, already on this machine (it is never pulled)
#   EVAL_SNAPSHOT    the folder with the base model's config.json and tokenizer files
#   EVAL_GPU         the index of a free GPU
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: embed.sh CHECKPOINT ANNOTATIONS IMAGES OUTPUT" >&2; exit 2; }
: "${EVAL_GEAR_IMAGE:?is not set}" "${EVAL_SNAPSHOT:?is not set}" "${EVAL_GPU:?is not set}"
checkpoint=$1 annotations=$2 images=$3 output=$4
[ -f "$EVAL_SNAPSHOT/config.json" ] || { echo "$EVAL_SNAPSHOT has no config.json" >&2; exit 2; }
[ ! -e "$output" ] || { echo "$output already exists" >&2; exit 2; }

results=$(dirname "$output")
config="$output.config.json"
echo '{"model": {"snapshot": "/eval/snapshot"}}' > "$config"
name="khai-eval-$$-$RANDOM"
# The container is not this script's child: when the harness stops the script, the container has to go too.
trap 'docker kill "$name" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$name" --pull=never --network none --gpus "device=$EVAL_GPU" --shm-size 8g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$checkpoint:/eval/checkpoint/$(basename "$checkpoint"):ro" -v "$EVAL_SNAPSHOT:/eval/snapshot:ro" \
  -v "$annotations:/eval/annotations.jsonl:ro" -v "$images:/eval/images:ro" -v "$results:/eval/results" \
  "$EVAL_GEAR_IMAGE" inference --model siglip2-pas \
  --checkpoint "/eval/checkpoint/$(basename "$checkpoint")" --config "/eval/results/$(basename "$config")" \
  --data /eval/annotations.jsonl --images /eval/images --output "/eval/results/$(basename "$output")" &
wait $!
