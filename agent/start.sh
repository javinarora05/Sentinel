#!/bin/sh
set -e

case "${MOCK_TOOLS_URL:-}" in
  ""|http://localhost:*|http://127.0.0.1:*)
    NEED_LOCAL_MOCK=1
    ;;
  *)
    NEED_LOCAL_MOCK=0
    ;;
esac

if [ "${START_LOCAL_MOCK_TOOLS:-0}" = "1" ] || [ "$NEED_LOCAL_MOCK" = "1" ]; then
  echo "Starting local mock-tools sidecar on 127.0.0.1:8081..."
  uvicorn --app-dir /app/mock-tools app:app --host 127.0.0.1 --port 8081 &
  export MOCK_TOOLS_URL="http://127.0.0.1:8081"
  sleep 1
fi

exec uvicorn agent.main:app --host 0.0.0.0 --port "${PORT:-8000}"
