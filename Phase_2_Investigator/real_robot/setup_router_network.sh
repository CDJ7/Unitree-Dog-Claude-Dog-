#!/usr/bin/env bash
# Connect to the Go2 through the APEx lab router (Netgear R6700v3, LAN 192.168.0.0/24, no internet),
# the same router the TurtleBot uses. The Go2 is cabled into a yellow LAN port on the router; its own
# address stays 192.168.123.161 (fixed by Unitree). The laptop's wired adapter, also on a router LAN port,
# gets BOTH subnets on one NetworkManager profile "go2-router":
#   192.168.123.222/24  first = primary: the Unitree SDK (CycloneDDS) binds by interface name and uses this one
#   192.168.0.2/24      the APEx station address (DHCP reservation in the router), so the TurtleBot still works
# No gateway on this profile: keep the school Wi-Fi for internet.
#
# Usage:  ./setup_router_network.sh detect            # list wired interfaces and their addresses
#         ./setup_router_network.sh add <iface>       # create the profile once (sudo), then bring it up
#         ./setup_router_network.sh up                # later sessions
#         ./setup_router_network.sh check             # addresses, ping dog + router, DDS address
#         ./setup_router_network.sh down              # back to your APEx profile (nmcli con up <its name>)
#         ./setup_router_network.sh remove            # delete the profile
set -euo pipefail
DOG=192.168.123.161
ROUTER=192.168.0.1
ADDRS="192.168.123.222/24,192.168.0.2/24"
CON=go2-router

cmd=${1:-detect}; iface=${2:-}

case "$cmd" in
  detect)
    ip -br addr
    echo; echo "Wired interfaces:"; ls /sys/class/net | grep -E '^(en|eth)' || true
    echo; echo "NetworkManager profiles:"; nmcli -t -f NAME,TYPE,DEVICE con show
    ;;
  add)
    [[ -n "$iface" ]] || { echo "interface name required (try: $0 detect)"; exit 1; }
    nmcli -t -f NAME con show | grep -qx "$CON" && sudo nmcli con delete "$CON"
    sudo nmcli con add type ethernet ifname "$iface" con-name "$CON" \
         ipv4.method manual ipv4.addresses "$ADDRS" ipv4.never-default yes \
         ipv6.method disabled connection.autoconnect no
    sudo nmcli con up "$CON"
    "$0" check
    ;;
  up)
    sudo nmcli con up "$CON"
    "$0" check
    ;;
  down)
    sudo nmcli con down "$CON"
    ;;
  remove)
    sudo nmcli con delete "$CON"
    ;;
  check)
    dev=$(nmcli -t -f NAME,DEVICE con show --active | awk -F: -v c="$CON" '$1==c{print $2}')
    if [[ -z "$dev" ]]; then echo "FAIL  profile $CON is not active: $0 up"; exit 1; fi
    echo "Interface $dev:"; ip -4 -o addr show "$dev" | awk '{print "   " $4}'
    first=$(ip -4 -o addr show "$dev" | awk '{print $4}' | head -1)
    [[ "$first" == 192.168.123.222/24 ]] && echo "PASS  192.168.123.222 is the primary address" \
      || echo "WARN  primary address is $first, not 192.168.123.222: $0 add $dev (recreates the profile)"
    ping -c 2 -W 1 "$ROUTER" >/dev/null && echo "PASS  router $ROUTER answers" || echo "WARN  router $ROUTER silent (cable in a LAN port?)"
    ping -c 2 -W 1 "$DOG" >/dev/null && echo "PASS  dog $DOG answers" || echo "FAIL  dog $DOG silent (dog on, its cable in a router LAN port?)"
    if [[ -f /tmp/cdds.LOG ]]; then
      echo "DDS (from the last Unitree SDK run, /tmp/cdds.LOG):"
      grep -iE "interface|selected" /tmp/cdds.LOG | grep -oE "192\.168\.[0-9]+\.[0-9]+" | sort -u | sed 's/^/   /'
    fi
    ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
