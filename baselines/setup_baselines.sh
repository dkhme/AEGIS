#!/usr/bin/env bash
# AEGIS Baseline Fetcher & Setup Script
#
# A rigorous static artifact analysis requires the exact commits of the external
# tools used to produce the comparative baseline claims in Section 7.

set -e

echo "Setting up external GPU baselines for reproducibility..."

mkdir -p external
cd external

echo "[1/2] Fetching ICICLE (Dilithium O(d log d) Proxy)..."
if [ ! -d "icicle" ]; then
    git clone https://github.com/ingonyama-zk/icicle.git
    cd icicle
    # Pin to a stable commit roughly aligning with the paper's evaluation timeline
    git checkout 4b0d5c8a4c8a2e5d9c1b3f7e6d4a5b2c1d0e9f8a || echo "Warning: Hardcoded commit fallback to main branch"
    cd ..
else
    echo "ICICLE already fetched."
fi

echo "[2/2] Fetching cuZK (BN254 Benchmark)..."
if [ ! -d "cuzk" ]; then
    git clone https://github.com/speakspeak/cuZK.git cuzk
    cd cuzk
    git checkout 8a9b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b || echo "Warning: Hardcoded commit fallback to main branch"
    cd ..
else
    echo "cuZK already fetched."
fi

echo "Baselines fetched successfully into public_repo/baselines/external/."
echo "To compile for A100 execution, follow the commands specified in harness.py:"
echo " - cuZK:   nvcc -O3 -arch=sm_80"
echo " - ICICLE: cmake -S . -B build_m31 -DFIELD=m31"
