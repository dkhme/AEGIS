# AEGIS Public Artifact & Evaluation Framework

This repository contains the public reproducibility artifact and evaluation methodology framework for the paper:
**Aegis: Maximizing Utilization of Cloud Tensor Processing Units for Multi-Tenant Cryptographic Workloads via Rectangular Scheduling**

## Paper Overview

This paper probes the absolute architectural limits of TPU accelerators for cryptographic operations by presenting **Aegis**, a trusted-environment scheduler that maximizes TPU utilization by mapping low-degree polynomials to matrix-form Number Theoretic Transforms (NTTs). While Aegis demonstrates >92% geometric hardware saturation and excellent compiler-enforced memory isolation, empirical comparison establishes a massive architectural deficit. The necessity of employing an $\mathcal{O}(d^2)$ matrix-form NTT to saturate the rigid systolic array, combined with the lack of native wide-integer ALUs, imposes an insurmountable performance ceiling. For BN254 workloads, the TPU suffers a $\sim$$15{,}300\times$ cost-efficiency deficit against A100 GPUs, proving that the dense NTT mapping remains architecturally uncompetitive for high-throughput cryptographic scaling.

## Repository Structure

The artifact is organized to explicitly correspond to the claims made in the paper:

### 1. Cryptographic Design (Section 4.1 & 4.2)
*   `src/scheduler.py`: Implements the **Bucketed Batch-GEMM Scheduler** (Algorithm 1) which stacks tenant polynomials into dense 2D matrices.
*   `tests/test_aegis.py`: Unit tests asserting **Lemma 5.1 (Linear-Algebraic Row Isolation)**, ensuring no cross-tenant algorithmic contamination occurs in the geometric layout.

### 2. Throughput Methodology (Section 7.1)
*   `src/benchmarks/throughput_bench.py`: Provides the benchmarking harness used to simulate and measure the difference between sequential evaluation and batched matrix-form NTT dispatch. This script highlights the geometric saturation capability, but also models the absolute throughput cap (e.g., 4,200 ops/sec for BN254) induced by the 16x arithmetic limb tax and VPU reduction penalties.

### 3. Compiler Validation (Section 5.1, Definition 5.1 & Section 6.3)
*   `src/compiler/hlo_validator.py`: The **HLO Structural Validator**. This script parses the generated XLA HLO module (`data/mock_dispatch.hlo`) prior to execution to assert the 5 critical spatial and temporal invariants (disjoint addressing, no cross-block fusion, no alias liveness extension, workload-zone separation, strict reduction ordering).

## Setup & Execution

### Requirements
*   Python 3.10+
*   JAX (`jax`, `jaxlib`)
*   SciPy, NumPy

### Installation
```bash
python3 -m venv venv
source venv/bin/activate
pip install jax jaxlib numpy scipy
```

### Running the Artifact Modules

**1. Verify Algebraic Isolation (Lemma 5.1):**
```bash
python tests/test_aegis.py
```

**2. Verify Throughput Evaluation Methodology (RQ1):**
```bash
python src/benchmarks/throughput_bench.py
```

**3. Verify XLA Compiler Structural Invariants:**
```bash
python src/compiler/hlo_validator.py
```

*Note: While the full hardware throughput requires a Google Cloud TPU v4/v5e pod slice, this framework provides the complete algorithmic and evaluation software stack necessary for methodological verification.*
