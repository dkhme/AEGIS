#!/usr/bin/env bash
# AEGIS DevOps Master Reproducibility Script
# 
# This script automates the environment setup and execution of the 
# public artifact benchmarks. 
# 
# For Google Cloud TPU/GPU execution, export physical execution flags.

set -e

echo "========================================================="
echo "AEGIS Artifact Reproducibility Suite"
echo "========================================================="

# 1. Setup Virtual Environment
echo "[1/5] Setting up isolated Python environment..."
python3 -m venv aegis_env
source aegis_env/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "Environment setup complete."

# 2. Run Unit & Integration Tests (Lemma 5.1 & Structural Invariants)
echo -e "\n[2/5] Validating Structural Isolation (Integration Tests)..."
python -m unittest tests/integration/test_integration.py

# 3. Run Throughput Benchmark (RQ1)
echo -e "\n[3/5] Executing Throughput Benchmark (RQ1)..."
python src/benchmarks/throughput_bench.py

# 4. Run Edge CDN Pipeline (RQ4/RQ5)
echo -e "\n[4/5] Executing E2E Edge Pipeline (RQ4/RQ5)..."
python src/benchmarks/e2e_pipeline.py --d 256 --n-proofs 128

# 5. Check Hardware Baselines Harness
echo -e "\n[5/5] Invoking GPU Baseline Harness..."
python baselines/harness.py --run-cuzk --run-icicle

echo "========================================================="
echo "Suite Execution Complete."
echo "Note: To replicate physical TPU/GPU numbers (e.g., 3,660 ops/sec),"
echo "provision a GCP TPU v4-8 pod slice and execute the scripts located"
echo "in the hardware_repo/ directory."
echo "========================================================="
