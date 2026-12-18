#!/usr/bin/env bash
# Restore a TradingAgents archive produced by scripts/ta-backup-ssd.sh.
#
# This overwrites the live PVC, so it requires --force. It suspends the weekly
# CronJob while restoring and resumes it afterwards. Run it on the Rancher
# Desktop host, where kubectl and the archive are available.
#
#   scripts/ta-restore-ssd.sh --force /mnt/ssd/backups/tradingagents-...tar.gz
#
# Drill it quarterly into a throwaway namespace or PVC, not only when
# something breaks. An archive that has never been restored is not a backup.
set -euo pipefail

export PATH="$HOME/.rd/bin:$HOME/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

NAMESPACE="${NAMESPACE:-tradingagents}"
PVC="${PVC:-tradingagents-data}"
CRONJOB="${CRONJOB:-tradingagents}"
KUBECTL="${KUBECTL:-kubectl}"

force=0
archive=""
for arg in "$@"; do
  case "$arg" in
    --force) force=1 ;;
    -* ) echo "Unknown option: $arg" >&2; exit 2 ;;
    * ) archive="$arg" ;;
  esac
done

if [ -z "$archive" ]; then
  echo "Usage: $0 --force <tradingagents-...tar.gz>" >&2
  exit 2
fi
if [ ! -f "$archive" ]; then
  echo "Archive not found: $archive" >&2
  exit 1
fi
if [ "$force" -ne 1 ]; then
  echo "Refusing to overwrite $PVC without --force." >&2
  echo "The archive contains: $(tar tzf "$archive" | head -5 | tr '\n' ' ')" >&2
  exit 1
fi
if ! gzip -t "$archive" 2>/dev/null; then
  echo "Archive is not a valid gzip file: $archive" >&2
  exit 1
fi

# The memory log is the irreplaceable part; refuse an archive without it.
if ! tar tzf "$archive" | grep -qE '^\./memory/trading_memory\.md$'; then
  echo "Archive does not contain ./memory/trading_memory.md; refusing." >&2
  exit 1
fi

pod="ta-restore-$(date -u +%Y%m%dT%H%M%SZ)"
suspended=0
cleanup() {
  "$KUBECTL" -n "$NAMESPACE" delete pod "$pod" --wait=false >/dev/null 2>&1 || true
  if [ "$suspended" -eq 1 ]; then
    "$KUBECTL" -n "$NAMESPACE" patch cronjob "$CRONJOB" --type merge \
      -p '{"spec":{"suspend":false}}' >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo "Suspending CronJob/$CRONJOB"
"$KUBECTL" -n "$NAMESPACE" patch cronjob "$CRONJOB" --type merge \
  -p '{"spec":{"suspend":true}}' >/dev/null
suspended=1

overrides=$(cat <<JSON
{"spec":{"automountServiceAccountToken":false,"securityContext":{"runAsUser":1000,"runAsGroup":1000,"fsGroup":1000},"containers":[{"name":"restore","image":"busybox:1.36","command":["sh","-c","sleep 300"],"volumeMounts":[{"name":"data","mountPath":"/data"}]}],"volumes":[{"name":"data","persistentVolumeClaim":{"claimName":"$PVC"}}]}}
JSON
)

echo "Starting $pod"
"$KUBECTL" -n "$NAMESPACE" run "$pod" --image=busybox:1.36 --restart=Never \
  --overrides="$overrides" >/dev/null
"$KUBECTL" -n "$NAMESPACE" wait --for=condition=Ready "pod/$pod" --timeout=120s >/dev/null

echo "Extracting $archive into $PVC"
"$KUBECTL" -n "$NAMESPACE" exec -i "$pod" -- tar xzf - -C /data <"$archive"

echo "Verifying memory log"
"$KUBECTL" -n "$NAMESPACE" exec "$pod" -- test -s /data/memory/trading_memory.md

echo "Resuming CronJob/$CRONJOB"
"$KUBECTL" -n "$NAMESPACE" patch cronjob "$CRONJOB" --type merge \
  -p '{"spec":{"suspend":false}}' >/dev/null

echo "Restore complete. Keep the archive until the next scheduled run succeeds."
