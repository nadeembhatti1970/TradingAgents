#!/usr/bin/env bash
# Archive the TradingAgents PVC to the external SSD.
#
# Run this on the Rancher Desktop host (the machine with /mnt/ssd mounted),
# not inside the cluster. It is deliberately host-level, like kube-trader's
# kt-backup-ssd.sh: the VM disk itself lives on the SSD, but a VM rebuild or a
# bad Helm uninstall can still delete the PVC. This archive is the recoverable
# copy.
#
# Schedule it with the matching systemd user timer:
#   systemctl --user daemon-reload
#   systemctl --user enable --now ta-backup-ssd.timer
#
# Restore with scripts/ta-restore-ssd.sh --force <archive>.
set -uo pipefail

export PATH="$HOME/.rd/bin:$HOME/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

NAMESPACE="${NAMESPACE:-tradingagents}"
PVC="${PVC:-tradingagents-data}"
DEST="${DEST:-/mnt/ssd/backups}"
# A second copy on the host's internal disk protects against SSD failure. It is
# small (the archive is a few MB), so keep it alongside the SSD copy.
LOCAL_COPY="${LOCAL_COPY:-$HOME/backups/tradingagents}"
LOG="${LOG:-$HOME/backups/ta-backup.log}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
KUBECTL="${KUBECTL:-kubectl}"

ts=$(date -u +%Y%m%dT%H%M%SZ)
out="$DEST/tradingagents-$ts.tar.gz"
tmp="$out.part"
# Pod names are RFC 1123 lowercase; the archive name keeps the readable T/Z.
pod="ta-backup-$(date -u +%Y%m%dt%H%M%Sz)"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >>"$LOG"; }
cleanup() { "$KUBECTL" -n "$NAMESPACE" delete pod "$pod" --wait=false >/dev/null 2>&1 || true; }
trap cleanup EXIT

if ! mountpoint -q /mnt/ssd; then
  log "SKIP ssd not mounted"
  exit 0
fi
mkdir -p "$DEST" || { log "FAIL cannot create $DEST"; exit 1; }

overrides=$(cat <<JSON
{"spec":{"automountServiceAccountToken":false,"securityContext":{"runAsUser":1000,"runAsGroup":1000,"fsGroup":1000},"containers":[{"name":"backup","image":"busybox:1.36","command":["sh","-c","sleep 300"],"volumeMounts":[{"name":"data","mountPath":"/data","readOnly":true}]}],"volumes":[{"name":"data","persistentVolumeClaim":{"claimName":"$PVC","readOnly":true}}]}}
JSON
)

if ! "$KUBECTL" -n "$NAMESPACE" run "$pod" --image=busybox:1.36 --restart=Never \
  --overrides="$overrides" >/dev/null 2>/tmp/ta-backup.err; then
  log "FAIL create pod: $(tail -1 /tmp/ta-backup.err 2>/dev/null)"
  exit 1
fi
if ! "$KUBECTL" -n "$NAMESPACE" wait --for=condition=Ready "pod/$pod" \
  --timeout=120s >/dev/null 2>/tmp/ta-backup.err; then
  log "FAIL pod not ready: $(tail -1 /tmp/ta-backup.err 2>/dev/null)"
  exit 1
fi

if "$KUBECTL" -n "$NAMESPACE" exec "$pod" -- tar czf - -C /data . \
  >"$tmp" 2>/tmp/ta-backup.err; then
  if ! gzip -t "$tmp" 2>/dev/null; then
    log "FAIL gzip integrity"
    rm -f "$tmp"
    exit 1
  fi
  size=$(stat -c %s "$tmp")
  if [ "$size" -lt 1000 ]; then
    log "FAIL size $size"
    rm -f "$tmp"
    exit 1
  fi
  mv "$tmp" "$out" && sync
  log "OK $out $size bytes"
  if mkdir -p "$LOCAL_COPY" 2>/dev/null && cp -a "$out" "$LOCAL_COPY/" 2>/dev/null; then
    log "OK local copy $LOCAL_COPY/$(basename "$out")"
  else
    log "WARN local copy failed: $LOCAL_COPY"
  fi
else
  log "FAIL tar: $(tail -1 /tmp/ta-backup.err 2>/dev/null)"
  rm -f "$tmp"
  exit 1
fi

find "$DEST" -maxdepth 1 -name 'tradingagents-*.tar.gz' \
  -mtime +"$RETENTION_DAYS" -delete 2>/dev/null
find "$LOCAL_COPY" -maxdepth 1 -name 'tradingagents-*.tar.gz' \
  -mtime +"$RETENTION_DAYS" -delete 2>/dev/null
