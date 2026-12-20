# Release validation environments

## Tested CPU scope

`constraints-cpu-py312-linux-x86_64.txt` captures the observed test environment:
Linux x86_64 (glibc 2.41), CPython 3.12.16, CPU PyTorch 2.7.1, NumPy 2.3.5,
Cryptography 51.0.1 and pytest 9.2.0. The independent C++ build used GCC 14.2
and Make 4.4.1. The constraints pin transitive packages and include the
recorded SHA-256 of the specific CPU PyTorch wheel, but do not hash every
dependency. These pins are for reproducibility, not a general support matrix.

From a clean source checkout and the matching Python and platform:

```bash
python3.12 -m venv .venv-cpu
VENV=.venv-cpu/bin/python
C=requirements/constraints-cpu-py312-linux-x86_64.txt
"$VENV" -m pip install -c "$C" pip setuptools
"$VENV" -m pip install --no-build-isolation -c "$C" '.[v2]' pytest
"$VENV" -m pip check
```

The base package does not require NumPy; install the `[v2]` extra for ordinary
v2 inference. Do not mix the CPU PyTorch URL above into a CUDA environment.

## CUDA acceptance remains separate

The CPU gate does not validate NVIDIA drivers, CUDA execution, the native
extension, or model quality on a deployed GPU. Before claiming CUDA support,
pin and record a tested tuple of the OS, Python, actual GPU and NVIDIA driver,
the PyTorch CUDA build, compiler/build tools (including Ninja if using the
native extension), Transformers, and the same immutable revision for the
model and tokenizer. Stage the approved model snapshot separately and test
ordinary inference from that snapshot on the target hardware.

For timing, identify the phase and workload, warm up separately, then repeat
with the requested device synchronized. Publish the raw latency samples as
well as median and nearest-rank p95. Report device capacity and PyTorch peak
allocated/reserved memory in bytes or GiB; allocator peaks are per process
since the most recent stats reset, not system-wide or phase-local by default.
