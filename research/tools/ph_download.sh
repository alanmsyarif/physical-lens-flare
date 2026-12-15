#!/bin/bash
# usage: ph_download.sh IDLIST OUTDIR RES FMT   e.g. ph_download.sh ids.txt research/hdri_screen 1k hdr
# Polite sequential Poly Haven downloader (CC0 assets). Uses the public files API to resolve URLs.
UA="lensflare-reference-research/1.0 (generic research client)"
while read -r id; do
  id=${id%$'\r'}
  [ -z "$id" ] && continue
  out="$2/${id}_$3.$4"
  [ -s "$out" ] && continue
  url=$(curl -s -A "$UA" "https://api.polyhaven.com/files/$id" | python -I -c "import json,sys; d=json.load(sys.stdin); print(d['hdri']['$3']['$4']['url'])")
  [ -z "$url" ] && { echo "NOURL $id"; continue; }
  curl -s -L -A "$UA" -o "$out" "$url" && echo "ok $id $(stat -c %s "$out")"
  sleep 0.5
done < "$1"
