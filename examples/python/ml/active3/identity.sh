#!/usr/bin/env bash
# Run locally at each rank. Exchange only the three public .crt files
# through an authenticated control channel. Never copy a peer's .key.
set -euo pipefail
umask 077
dir=$1
rank=$2
[[ $rank =~ ^[012]$ ]]
mkdir -p "$dir"
[[ ! -e "$dir/$rank.key" && ! -e "$dir/$rank.crt" ]]
openssl req -new -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
    -days 7 -sha256 -subj "/CN=p$rank.active3.test" \
    -addext "subjectAltName=DNS:p$rank.active3.test" \
    -addext "basicConstraints=critical,CA:FALSE" \
    -addext "keyUsage=critical,digitalSignature" \
    -addext "extendedKeyUsage=serverAuth,clientAuth" \
    -keyout "$dir/$rank.key" -out "$dir/$rank.crt"
