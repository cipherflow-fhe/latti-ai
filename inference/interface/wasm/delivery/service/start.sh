#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$PWD"
image="$(sed -n 's/.*"imageTag": "\([^"]*\)".*/\1/p' manifest.json)"
[[ -n "$image" ]] || { echo 'Missing image tag' >&2; exit 1; }
sha256sum -c SHA256SUMS
docker load -i image/fhe-service-v2.1.tar.gz
service_data="${LATTI_SERVICE_DATA:-$PWD/run-data}"
mkdir -p "$service_data"
service_data="$(cd "$service_data" && pwd)"
docker run -d --user "$(id -u):$(id -g)" --name "${LATTI_CONTAINER_NAME:-latti-fhe-v21}" --gpus all \
  -p "127.0.0.1:${LATTI_API_PORT:-58996}:58996" -p "127.0.0.1:${LATTI_WEB_PORT:-8000}:8000" \
  -v "$root:/delivery:ro" -v "$service_data:/data" \
  -e DELIVERY_ROOT=/delivery -e GPU_DEVICES=0 -e GOMEMLIMIT=16GiB \
  -e RESIDENT_SERVER_ENABLED=false -e ISOLATE_GPU_TASK_PROCESS=true \
  -e SUPPRESS_NATIVE_OUTPUT="${SUPPRESS_NATIVE_OUTPUT:-true}" \
  -e HEONGPU_DEVICE_POOL_MAX_BYTES=42949672960 \
  -e HEONGPU_DEVICE_POOL_INITIAL_BYTES=21474836480 "$image"
printf '服务数据目录：%s\n网页：http://localhost:%s/\n' "$service_data" "${LATTI_WEB_PORT:-8000}"
