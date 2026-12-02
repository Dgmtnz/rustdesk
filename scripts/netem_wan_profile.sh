#!/usr/bin/env bash
set -euo pipefail

# Configure Linux tc netem WAN impairment profiles on a network interface for two-machine LAN testing.

ONE_WAY=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] <iface> <profile>
       $(basename "$0") --help

Configure Linux tc netem WAN impairment on <iface> for two-machine LAN benchmarks.

Profiles (symmetric defaults: apply the same profile on BOTH endpoints):
  lan               Clear netem qdisc (native LAN)
  regional          delay 12.5ms 1ms loss 0.1% rate 150mbit
                    (~25 ms symmetric RTT, ~0.2% round-trip loss, 150 Mbps)
  long-distance     delay 30ms 2.5ms loss 0.5% rate 50mbit
                    (~60 ms symmetric RTT, ~1.0% round-trip loss, 50 Mbps)
  intercontinental  delay 75ms 6ms loss 1.5% rate 25mbit
                    (~150 ms symmetric RTT, ~3.0% round-trip loss, 25 Mbps)
  clear             Alias for 'lan' (remove root qdisc)
  status            Inspect active qdisc via 'tc qdisc show dev <iface>' (no root needed)

Options:
  --one-way         Apply full RTT delay/loss on a single host's egress instead of
                    splitting symmetrically across both machines:
                      regional:         delay 25ms 2ms loss 0.2% rate 150mbit
                      long-distance:    delay 60ms 5ms loss 1.0% rate 50mbit
                      intercontinental: delay 150ms 12ms loss 3.0% rate 25mbit
  --dry-run         Print exact tc commands without modifying the interface
  -h, --help        Show this help message

Examples:
  sudo ./scripts/netem_wan_profile.sh eth0 regional
  ./scripts/netem_wan_profile.sh eth0 status
  sudo ./scripts/netem_wan_profile.sh eth0 clear
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --one-way)
      ONE_WAY=1
      shift
      ;;
    --dry-run|-n)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      die "unknown option: $1 (try --help)"
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ne 2 ]]; then
  usage >&2
  exit 1
fi

IFACE="${POSITIONAL[0]}"
PROFILE="${POSITIONAL[1]}"

command -v tc >/dev/null 2>&1 || die "missing required tool: tc (iproute2)"
[[ -d "/sys/class/net/${IFACE}" ]] || die "network interface not found: ${IFACE}"

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

require_root() {
  if [[ "${DRY_RUN}" -eq 0 && "${EUID}" -ne 0 ]]; then
    die "root privileges required for profile '${PROFILE}' (re-run with sudo)"
  fi
}

case "${PROFILE}" in
  status)
    echo "+ tc qdisc show dev ${IFACE}"
    tc qdisc show dev "${IFACE}"
    exit 0
    ;;
  lan|clear)
    require_root
    echo "+ tc qdisc del dev ${IFACE} root"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      tc qdisc del dev "${IFACE}" root 2>/dev/null || true
      tc qdisc show dev "${IFACE}"
    fi
    exit 0
    ;;
  regional)
    if [[ "${ONE_WAY}" -eq 1 ]]; then
      NETEM_ARGS=(delay 25ms 2ms loss 0.2% rate 150mbit)
      NOTE="one-way egress (~25 ms RTT, ~0.2% loss, 150 Mbps)"
    else
      NETEM_ARGS=(delay 12.5ms 1ms loss 0.1% rate 150mbit)
      NOTE="symmetric per-end (~25 ms RTT when applied on both ends, 150 Mbps)"
    fi
    ;;
  long-distance)
    if [[ "${ONE_WAY}" -eq 1 ]]; then
      NETEM_ARGS=(delay 60ms 5ms loss 1.0% rate 50mbit)
      NOTE="one-way egress (~60 ms RTT, ~1.0% loss, 50 Mbps)"
    else
      NETEM_ARGS=(delay 30ms 2.5ms loss 0.5% rate 50mbit)
      NOTE="symmetric per-end (~60 ms RTT and ~1% RT loss when applied on both ends, 50 Mbps)"
    fi
    ;;
  intercontinental)
    if [[ "${ONE_WAY}" -eq 1 ]]; then
      NETEM_ARGS=(delay 150ms 12ms loss 3.0% rate 25mbit)
      NOTE="one-way egress (~150 ms RTT, ~3.0% loss, 25 Mbps)"
    else
      NETEM_ARGS=(delay 75ms 6ms loss 1.5% rate 25mbit)
      NOTE="symmetric per-end (~150 ms RTT and ~3% RT loss when applied on both ends, 25 Mbps)"
    fi
    ;;
  *)
    die "unknown profile: ${PROFILE} (expected: lan, regional, long-distance, intercontinental, clear, status)"
    ;;
esac

require_root
echo "# Applying profile '${PROFILE}' on ${IFACE}: ${NOTE}"
run_cmd tc qdisc replace dev "${IFACE}" root netem "${NETEM_ARGS[@]}"
if [[ "${DRY_RUN}" -eq 0 ]]; then
  tc qdisc show dev "${IFACE}"
fi
