# AEGIS – Public Artifact Repository

**Aegis: Maximizing Utilization of Cloud Tensor Processing Units for
Multi-Tenant Cryptographic Workloads via Rectangular Scheduling**

---

## Paper Overview

AEGIS serves as a functional-isolation measurement vehicle designed to empirically probe the absolute architectural limits of TPU accelerators for cryptographic operations. It maximizes TPU utilization for
multi-tenant cryptographic workloads by mapping low-degree polynomial
evaluations to matrix-form Number Theoretic Transforms (NTTs) via a
**Bucketed Batch-GEMM Scheduler** and a **Workload Segregation Engine**.

By stacking N tenant polynomials into a dense N × d\_max matrix, AEGIS
converts chronically under-utilized sequential dispatches into a single
O(N d²) batched matrix multiplication that saturates the systolic array
(>92% TensorCore utilization) while enforcing strict compiler-mediated spatial
isolation between tenants.

**Key negative measurement result** (Section 7): AEGIS successfully isolates tenants and saturates the hardware, but proves that the underlying architectural mismatch is fundamental and structural. The mandatory O(d²) matrix-form NTT mapping is asymptotically uncompetitive against the O(d log d) GPU NTT, yielding an insurmountable **~11,300× cost-efficiency deficit** for BN254 against an A100 GPU running SPPARK/ICICLE. This conclusively demonstrates that while TPUs offer robust compiler-enforced isolation, they are architecturally uncompetitive for high-throughput cryptographic scaling.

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
│   ├── scheduler.py                 # Algorithm 1: Bucketed Batch-GEMM Scheduler
│   ├── isolation.py                 # Workload Segregation Engine scaffolding + HLO fragment
│   ├── co_scheduler.py              # Two-Tier Co-Scheduler (Section 4.2, RQ4)
│   │
│   ├── compiler/
│   │   └── hlo_validator.py         # HLO Structural Validator (Definition 5.1, Section 6.3)
│   │
│   └── benchmarks/
│       ├── throughput_bench.py      # RQ1: headline throughput methodology (Section 7.1)
│       ├── crossover_bench.py       # RQ2: empirical crossover sweep (Section 7.2, Figure 3)
│       └── e2e_pipeline.py          # RQ5: end-to-end CDN edge pipeline (Section 7.5)
│
├── tests/
│   └── test_aegis.py                # Lemma 5.1 unit tests + validator scaffolding
│
├── data/
│   └── mock_dispatch.hlo            # Example compiled HLO module for validator demo
│
└── hardware_repo/                   # Physical hardware deployment (TPU v4/v5e, A100)
    ├── README.md
    ├── main_tpu_workload.py         # TPU v4/v5e deployment script
    ├── main_gpu_workload.py         # A100 GPU deployment script
    └── src/
        ├── erns_math.py             # BN254: 4-limb u8×s8 TensorCore decomposition (Section 6.2)
        ├── dilithium_math.py        # Dilithium: 3-limb u8×s8 decomposition (Section 6.2)
        ├── gpu_math.py              # GPU native int32 dot (no limb tax)
        ├── weaver_hardware.py       # Hardware-deployable scheduler
        └── isolation_hardware.py   # JAX lax.optimization_barrier flush kernel
```

---

## Mapping to Paper Claims

### Section 4.1–4.2 — Bucketed Batch-GEMM Scheduler & Co-Scheduler

| File | Claim |
|------|-------|
| `src/scheduler.py` | **Algorithm 1**: groups N polynomials into degree buckets, pads to d\_max, stacks into a dense N × d\_max tensor. Bypasses O(N³) block-diagonal inflation. |
| `src/co_scheduler.py` | **Two-Tier Co-Scheduler**: maps Dilithium (3-limb) and BN254 (4-limb) batches to independent TensorCore cores of a TPU pod slice for concurrent execution. |

### Section 5.1 — Correctness (Lemma 5.1 & Theorem 5.2)

| File | Claim |
|------|-------|
| `tests/test_aegis.py` | **Lemma 5.1** (Linear-Algebraic Row Isolation): asserts output row i = v\_i · W, strictly independent of v\_j for j ≠ i. |
| `hardware_repo/src/erns_math.py` | **Theorem 5.2** (Accumulator Exactness): 4-limb u8×s8 decomposition generating 16 cross-products per pointwise mul, accumulated into s32 TensorCore registers without overflow (d\_max ≤ 16,576 for BN254). |
| `hardware_repo/src/dilithium_math.py` | 3-limb u8×s8 decomposition for Dilithium (23-bit Q), 9 cross-products per mul, d\_max ≤ 22,102. |

### Section 6 — Implementation

| File | Claim |
|------|-------|
| `src/isolation.py` | Workload Segregation Engine scaffolding; includes the verbatim HLO fragment demonstrating `aegis_flush_and_clear` and `memory_space` annotations. |
| `src/compiler/hlo_validator.py` | **HLO Structural Validator** (Definition 5.1): asserts all 5 invariants (disjoint addressing, no cross-block fusion, no alias liveness extension, workload-zone separation, strict reduction ordering). Imposes ~4.5 ms overhead per module; zero per-dispatch latency. |
| `data/mock_dispatch.hlo` | Example compiled HLO module exercising the validator. |

### Section 7 — Evaluation

| File | Research Question | Key Result (Physical Hardware) |
|------|-------------------|-------------------------------|
| `src/benchmarks/throughput_bench.py` | **RQ1**: headline throughput | Dilithium: **110,000 ± 1,200 ops/sec** (TPU v4-8); BN254: **3,660 ops/sec**. A100 deficit: ~1,970× (Dilithium), ~11,300× (BN254). |
| `src/benchmarks/crossover_bench.py` | **RQ2**: crossover degree d\_cross | No crossover exists: GPU advantage widens quadratically with d. At d=4096 the TPU is functionally obsolete. |
| `src/isolation.py` (ablation context) | **RQ3**: Workload Segregation overhead | Zero runtime latency (enforced at AOT compilation). HLO validator: ~4.5 ms/module. |
| `src/co_scheduler.py` | **RQ4**: heterogeneous co-scheduling | Dilithium −8%, BN254 −5.5% degradation from HBM/DMA contention. TensorCore compute isolated. |
| `src/benchmarks/e2e_pipeline.py` | **RQ5**: end-to-end CDN pipeline | 28.6× matrix-form NTT speedup → 20.3× end-to-end ZK pipeline speedup (d=8192 gates). |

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

**1. Unit tests — Lemma 5.1 algebraic isolation:**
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

**5. RQ5 — End-to-end CDN edge pipeline:**
```bash
python src/benchmarks/e2e_pipeline.py
python src/benchmarks/e2e_pipeline.py --d 8192 --n-proofs 32
```

**6. HLO Structural Validator (Definition 5.1):**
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
  without modification.
- The public artifact excludes internal GCP orchestration scripts for the physical
  TPU pod slice execution environment.
tion environment.
