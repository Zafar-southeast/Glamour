#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-configs/glamor/dblp_v12.yaml}"
DEVICE_VALUE="${2:-}"
DEVICE_ARGS=()
if [[ -n "$DEVICE_VALUE" ]]; then
  DEVICE_ARGS=(--device "$DEVICE_VALUE")
fi

glamor validate-data --config "$CONFIG_PATH"
glamor prepare --config "$CONFIG_PATH" "${DEVICE_ARGS[@]}"
glamor validate-rdf --config "$CONFIG_PATH"
glamor train --config "$CONFIG_PATH" "${DEVICE_ARGS[@]}"
glamor evaluate --config "$CONFIG_PATH" "${DEVICE_ARGS[@]}"
