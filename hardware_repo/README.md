# AEGIS Hardware Deployment Repository

This repository contains the physical deployment code for running the Aegis scheduler directly on Google Cloud TPU and NVIDIA GPU hardware. 

While the `public_repo` (Evaluation Methodology Artifact) uses high-level algebraic abstraction to prove mathematical isolation and calculate side-channel capacities, **this repository bridges the gap to silicon**. It explicitly handles the contrasting architectural constraints of AI accelerators: the strict 8-bit limitations of TPU Matrix Multiply Units (TensorCore) versus the native 32-bit capabilities of NVIDIA GPU Streaming Multiprocessors (SMs).

## 1. TPU Deployment (v4 / v5e)

### Provisioning the TPU VM
Ensure you have provisioned a TPU VM. For example, a single TPU v4 host:
```bash
gcloud compute tpus tpu-vm create aegis-eval-node \
  --zone=us-central2-b \
  --accelerator-type=v4-8 \
  --version=tpu-vm-base
```

### Environment Setup
SSH into the TPU VM and install the TPU-specific JAX wheels. **Do not use standard PyPI JAX**, as it will default to CPU execution.
```bash
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
pip install numpy
```

### Execution
Run the primary TPU workload script. This pipeline invokes the 16-way multi-limb decomposition required to safely execute 32-bit cryptography on the 8-bit TensorCore.
```bash
python3 main_tpu_workload.py --iterations=5000
```

## 2. NVIDIA GPU Deployment (A100)

### Provisioning the GPU VM
Provision an NVIDIA A100 instance using Google Cloud Compute Engine (Deep Learning VM image recommended):
```bash
gcloud compute instances create aegis-gpu-node \
  --zone=us-central1-c \
  --machine-type=a2-highgpu-1g \
  --image-family=common-cu121-debian-11 \
  --image-project=deeplearning-platform-release \
  --maintenance-policy=TERMINATE
```

### Environment Setup
SSH into the VM and install the CUDA-enabled JAX distribution.
```bash
pip install -U "jax[cuda12]"
pip install numpy
```

### Execution
Run the GPU workload script. This pipeline bypasses the "limb tax" and executes native 32-bit integer arithmetic directly on the GPU's ALUs.
```bash
python3 main_gpu_workload.py --iterations=5000
```

## Architectural Notes (Why these two scripts differ)

1. **The TPU Limb Tax (`src/erns_math.py`)**: The TPU TensorCore does not support `int32 * int32` matrix multiplication. Sending `int32` to the `jnp.dot` function forces XLA to route the math to the Vector Processing Unit (VPU), destroying throughput. To run on the TensorCore, we explicitly decompose the 32-bit integers into four 8-bit limbs (`jnp.int8`), compute 16 separate cross-products, and accumulate them into the TensorCore's native `int32` registers.
2. **Native GPU Math (`src/gpu_math.py`)**: Modern NVIDIA GPUs feature robust 32-bit integer ALUs within their CUDA cores. The GPU implementation requires zero limb decomposition. This architectural advantage — combined with the GPU's ability to run the optimal O(d log d) NTT rather than AEGIS's O(d²) matrix-form NTT — is what drives the massive cost-efficiency deficit documented in the paper's Evaluation section (Section 7.1): **~508× to 584× for Dilithium** (A100/cuDilithium vs. TPU v5p/v4) and **[5,550×, 6,900×] for BN254** (A100/cuZK vs. TPU v5p/v4).
3. **Temporal Flushing (`src/isolation_hardware.py`)**: Both pipelines utilize `jax.lax.optimization_barrier` to synthesize a 0x0 accumulator scrub, strictly preventing the XLA dead-code eliminator from eliding the flush instruction and establishing an operational residue bound.