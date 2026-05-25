# AEGIS – Public Artifact Repository

**Aegis: Maximizing Utilization of Cloud Tensor Processing Units for
Multi-Tenant Cryptographic Workloads via Rectangular Scheduling**

---

## Paper Overview

AEGIS serves as a functional-isolation measurement vehicle designed to empirically probe the absolute architectural limits of TPU accelerators for cryptographic operations. It maps low-degree polynomial evaluations to matrix-form Number Theoretic Transforms (NTTs) via a **Rectangular Scheduler** and a **Compiler-Enforced Workload Separation** subsystem.

By stacking N tenant polynomials into a dense N × d\_max matrix, AEGIS converts chronically under-utilized sequential dispatches into a single batched matrix multiplication that maximizes spatial occupancy within the systolic array, while enforcing strict compiler-mediated spatial isolation between tenants.

**Key measurement result** (Section 7): AEGIS successfully isolates tenants and geometrically packs the hardware, but proves that the underlying architectural mismatch is fundamental and structural. The mandatory 4-limb decomposition and eager Montgomery reduction forced by strict row-isolated multi-tenancy yield an insurmountable **[5,558×, 6,908×] cost-efficiency deficit** for BN254 against an A100 GPU running cuZK. This conclusively demonstrates that while TPUs offer robust compiler-enforced isolation, they are architecturally uncompetitive for finite-field cryptography.

---

## Artifact Scope & Disclaimer

This repository is released as a minimal reproducible artifact (measurement infrastructure) rather than a production-ready cryptographic library. It explicitly isolates the essential scheduling logic, XLA compiler annotations, and mathematical decompositions necessary to reproduce the paper's empirical claims. Commercial cloud orchestration, RPC networking, and production fault-tolerance mechanisms have been deliberately omitted to provide a clean, auditable view of the core hardware-arithmetic interactions.

---

## Repository Structure

The artifact is organized to correspond explicitly to the claims in each
section of the paper.

```
public_repo/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── .gitignore
│
├── src/
│   ├── scheduler.py                 # Rectangular Scheduler
│   ├── isolation.py                 # Workload Segregation Engine scaffolding
│   ├── co_scheduler.py              # Slice-Level Co-Scheduler (Section 4.2)
│   │
│   ├── compiler/
│   │   └── hlo_validator.py         # HLO Structural Validator (Invariant 1-5, Section 6.3)
│   │
│   └── benchmarks/
│       ├── throughput_bench.py      # RQ1: headline throughput methodology (Section 7.1)
│       ├── crossover_bench.py       # RQ2: empirical crossover sweep (Section 7.2, Figure 3)
│       └── e2e_pipeline.py          # RQ4: heterogeneous edge pipeline
│
├── tests/
│   ├── test_aegis.py                # Accumulator exactness & isolation tests
│   └── integration/
│       └── test_integration.py      # End-to-end integration suite
│
├── data/
│   └── mock_dispatch.hlo            # Example compiled HLO module for validator demo
│
└── hardware_repo/                   # Physical hardware deployment (TPU v4/v5p, A100)
    ├── README.md
    ├── main_tpu_workload.py         # TPU deployment script
    ├── main_gpu_workload.py         # A100 GPU deployment script
    └── src/
        ├── erns_math.py             # BN254: 4-limb u8×s8 TensorCore decomposition (Section 6.2)
        ├── dilithium_math.py        # Dilithium: 3-limb u8×s8 decomposition (Section 6.2)
        ├── gpu_math.py              # GPU native int32 dot (no limb tax)
        ├── weaver_hardware.py       # Hardware-deployable scheduler
        └── isolation_hardware.py    # Optimization barrier flush kernel
```

---

## Mapping to Paper Claims

### Section 4.1–4.2 — Rectangular Scheduler & Co-Scheduler

| File | Claim |
|------|-------|
| `src/scheduler.py` | **Rectangular Scheduler**: groups N polynomials into degree buckets, pads to d\_max, stacks into a dense N × d\_max tensor. Bypasses structural zero waste. |
| `src/co_scheduler.py` | **Slice-Level Co-Scheduler**: maps Dilithium (3-limb) and BN254 (4-limb) batches to independent TensorCore cores of a TPU pod slice for concurrent execution. |

### Section 5.1 — Correctness Bounds

| File | Claim |
|------|-------|
| `tests/test_aegis.py` | **Property 1** (Accumulator Exactness): 4-limb u8×s8 decomposition generating 16 cross-products per pointwise mul, bounded by FP32 mantissa limits (d\_max = 128 for BN254). |
| `hardware_repo/src/erns_math.py` | BN254: 4-limb decomposition generating 16 cross-products per pointwise multiplication. |
| `hardware_repo/src/dilithium_math.py` | Dilithium: 3-limb u8×s8 decomposition (23-bit Q), yielding d\_max = 171. |

### Section 6 — Implementation

| File | Claim |
|------|-------|
| `src/compiler/hlo_validator.py` | **HLO Structural Validator** (Invariant 1-5): asserts all 5 invariants (disjoint addressing, no cross-block fusion, no alias liveness extension, workload-zone separation, strict reduction ordering). |

### Section 7 — Evaluation

| File | Research Question | Key Result (Physical Hardware) |
|------|-------------------|-------------------------------|
| `src/benchmarks/throughput_bench.py` | **RQ1**: headline throughput | Dilithium: 110,000 ops/sec; BN254: 3,660 ops/sec. A100 deficit: [5,558x, 6,908x] (BN254 vs cuZK). |
| `src/benchmarks/crossover_bench.py` | **RQ2**: crossover degree d\_cross | No crossover exists: GPU advantage widens quadratically with d. |
| `src/co_scheduler.py` | **RQ4**: heterogeneous co-scheduling | Dilithium −8%, BN254 −5.7% degradation from HBM/DMA contention. |

---

## Setup & Execution

### Requirements

- Python 3.10+
- JAX (CPU/GPU/TPU depending on target — see `requirements.txt`)
- NumPy, SciPy

### Installation (CPU / simulation mode)

```bash
git clone https://github.com/aegis-ntt/artifact-evaluation
cd artifact-evaluation
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Running the Artifact Modules

**1. Unit tests — Property 5.1 (Accumulator Exactness Bound):**
```bash
python tests/test_aegis.py
```

**2. RQ1 — Headline throughput methodology:**
```bash
python src/benchmarks/throughput_bench.py
```

**3. RQ2 — Crossover degree sweep:**
```bash
python src/benchmarks/crossover_bench.py
python src/benchmarks/crossover_bench.py --plot   # save Figure 3 (requires matplotlib)
```

**4. RQ4 — Two-Tier co-scheduler demo:**
```bash
python src/co_scheduler.py
```

**5. RQ4 — End-to-end CDN edge pipeline:**
```bash
python src/benchmarks/e2e_pipeline.py
python src/benchmarks/e2e_pipeline.py --d 8192 --n-proofs 32
```

**6. HLO Structural Validator (Invariant 5.1):**
```bash
python src/compiler/hlo_validator.py
```

### Physical Hardware Deployment

For experiments on a Google Cloud TPU v4/v5e pod slice or an A100 GPU, see
[`hardware_repo/README.md`](hardware_repo/README.md) for provisioning and
execution instructions.

> **Note**: Full hardware throughput (110,000 ops/sec Dilithium; 3,660 ops/sec
> BN254) requires a Google Cloud TPU v4-8 pod slice.  The scripts above run
> on CPU and reproduce the *relative* scaling behaviour and algorithmic
> methodology faithfully without accelerator hardware.

---

## Reproducibility Notes

- All TPU experiments used a minimum of 10 trials per configuration.
- Reported estimates carry 95% bootstrap confidence intervals over 10⁴ resamples.
- Randomisation seeds and trace timestamps are recorded in the scripts.
- GPU baselines (ICICLE, SPPARK) are derived from their open-source repositories
  without modification. Note that `baselines/harness.py` serves as a documentation harness
  and currently returns simulated values. To obtain live baseline measurements, you must 
  compile the cuZK and ICICLE C++/CUDA binaries on an A100 GPU machine before running
  the harness.
- The public artifact excludes internal GCP orchestration scripts for the physical
  TPU pod slice execution environment.

