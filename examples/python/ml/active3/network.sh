#!/usr/bin/env bash
# Temporary Linux WAN emulation. Only traffic destined for the benchmark
# server ports on the other two hosts enters a delayed/rate-limited class.
set -euo pipefail
action=$1
dev=$2
handle=7317
root() { tc qdisc show dev "$dev" | sed -n '1p'; }
stop() {
    if [[ $(root) == "qdisc htb $handle: root"* ]]; then
        tc qdisc del dev "$dev" root
    fi
    [[ $(root) == "qdisc mq 0: root"* ]]
}
if [[ $action == stop ]]; then stop; exit; fi
[[ $action == start && $# == 7 ]]
rate=$3
delay=$4
port=$5
shift 5
[[ $(root) == "qdisc mq 0: root"* ]]
[[ -z $(tc filter show dev "$dev" root) ]]
[[ -z $(tc qdisc show dev "$dev" | grep -vE '^qdisc (mq 0: root|fq_codel 0: parent :)' || true) ]]
trap stop ERR
tc qdisc replace dev "$dev" root handle "$handle:" htb default 10
tc class add dev "$dev" parent "$handle:" classid "$handle:10" htb rate 100gbit ceil 100gbit quantum 60000
id=11
for host in "$@"; do
    tc class add dev "$dev" parent "$handle:" classid "$handle:$id" htb rate "$rate" ceil "$rate" burst 128k quantum 60000
    tc qdisc add dev "$dev" parent "$handle:$id" handle "$id:" netem delay "$delay" limit 40000
    for field in dport sport; do
        tc filter add dev "$dev" parent "$handle:" protocol ip prio 1 u32 \
           match ip dst "$host/32" match ip protocol 6 0xff \
           match ip "$field" "$port" 0xffff flowid "$handle:$id"
    done
    ((++id))
done
tc qdisc show dev "$dev"
trap - ERR
