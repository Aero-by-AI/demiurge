#!/bin/sh
# Opens the panel with the engine of build_card.sh: http://127.0.0.1:8210
# The output matrix and the large matrices of the linear layers go to the card while it is the faster one, and the experts stay where they come faster.
# CACHE_GB and CARD_GB: the most the experts may take of the memory and of the card. RESERVE_GB and CARD_RESERVE_GB: what stays free of each.
# CARD_EXPERTS=1: starts with the experts multiplied on the card (AMD only; the page can change it).
cd "$(dirname "$0")" || exit 1
export ENGINE="${ENGINE:-$PWD/engine/linux-card/demiurge}" CARD="${CARD:-1}" CARD_LINEAR="${CARD_LINEAR:-1}" HOMES="${HOMES:-auto}" RESOURCES="${RESOURCES:-1}"
export CACHE_GB="${CACHE_GB:-10}" RESERVE_GB="${RESERVE_GB:-2}" PARTS="${PARTS:-0}" OMP_PLACES="${OMP_PLACES:-cores}" OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
[ -x "$ENGINE" ] || { echo "no engine at $ENGINE: run build_card.sh first" >&2; exit 1; }
exec sh start.sh "$@"
