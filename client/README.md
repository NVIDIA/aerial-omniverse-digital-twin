# NVIDIA Aerial Omniverse Digital Twin Client

C++ and Python client libraries for configuring and running AODT simulations over gRPC. They support remote data transfer over gRPC and optional CUDA IPC for local GPU transfers.

## Platform Support

| Platform            | CUDA | gRPC | Transport mode                   |
| ------------------- | ---- | ---- | -------------------------------- |
| Linux with GPU      | yes  | yes  | LOCAL_IPC (co-located) or REMOTE |
| WSL2 with GPU       | yes  | yes  | LOCAL_IPC (co-located) or REMOTE |
| Linux / WSL2 no GPU | no   | yes  | REMOTE (CPU only)                |
| macOS               | no   | yes  | REMOTE (CPU only)                |
| Windows (MSVC)      | no   | yes  | REMOTE (CPU only)                |

CUDA is detected automatically at configure time. The build adapts to what's available.

**In-memory data transfer** (`fetch_buffer`, `to_numpy`, `to_numpy_all_cir`) is available through gRPC in `REMOTE` mode. When the client and worker are co-located on the same GPU, `LOCAL_IPC` can use CUDA IPC for zero-copy local GPU access.

The client and shared configuration or allocation-buffer objects are not generally thread-safe. Use them from one thread at a time, or protect shared access with a lock. The documented `cancel_simulation()` call from another thread is supported; it must not wait on a lock held by the operation being cancelled.

**Running the examples requires a worker.** The client connects to a Digital Twin server managed by the worker stack. See [`deploy/README.md`](../deploy/README.md) for setup instructions, including [getting a map](../deploy/README.md#getting-a-map-for-the-example-scenarios) for scenarios that load a GIS scene.

## Install via pip (recommended)

For the Python client, no build is needed.

Installing into a Python virtual environment (`venv`, conda, or similar) is recommended. On macOS with Homebrew Python, and on recent Debian or Ubuntu with system Python, `pip install` outside a virtual environment fails with `externally-managed-environment` (PEP 668). To create one: `python3 -m venv .venv && source .venv/bin/activate`.

```bash
pip install aodt_client
```

```python
import aodt_client
from aodt_client.config import SimConfig
```

Wheels are available for Linux (x86_64 and aarch64), Windows, and macOS, Python 3.11–3.14 and 3.14t. Native dependencies are bundled — no CUDA Toolkit or gRPC installation is needed. Importing the client on free-threaded Python enables the global interpreter lock (GIL); this is interpreter compatibility, not GIL-free execution. `REMOTE` mode works on any machine; `LOCAL_IPC` (Linux, co-located with the worker) needs only the NVIDIA driver, which the worker already requires. Build from source (instructions below) for the C++ library or a development setup.

On Windows the client needs the Microsoft Visual C++ Redistributable (2015 or later, x64), which most machines already have; if `import aodt_client` fails with "DLL load failed", install it from https://aka.ms/vs/17/release/vc_redist.x64.exe or with `winget install Microsoft.VCRedist.2015+.x64`.

Regular Python installs include DuckDB, Pandas, and Iceberg for persisted-results analysis. Python 3.14t installs only the core client dependencies because DuckDB has no prebuilt wheel for it.

## Installing from Source

Everything in this section is the source-build path — needed only for the C++ client library or development on the client itself. If you just want the Python client, use `pip install` above and skip this section entirely.

### Quickstart via Container

If you have Docker, this is the easiest path on Linux systems. The CI image ships with all build and runtime prerequisites pre-installed — no manual dependency setup required.

```bash
# From the repository root — open an interactive shell inside the container
./client/container/run.sh

# Or run a single command directly, e.g. build the client
./client/container/run.sh cmake -B client/build -DCMAKE_BUILD_TYPE=Release client/
./client/container/run.sh cmake --build client/build -j$(nproc)
```

See [container/README.md](container/README.md) for full details including how to rebuild the image.

If you prefer to install directly on your system instead of using the container, for easier integration into your own application, follow the instructions below.

### Linux

#### Prerequisites

From the `client/` directory:

```bash
sudo apt-get update
sudo apt-get install -y cmake protobuf-compiler-grpc libgrpc++-dev pkg-config python3-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install pybind11 pyyaml omegaconf pytest numpy 'pyiceberg[pyarrow,s3fs]' duckdb pandas
```

Docker and the NVIDIA Container Toolkit are required to run the worker. See [deploy/README.md](../deploy/README.md) for installation instructions.

CUDA Toolkit is optional. If present, it enables CUDA IPC for local GPU transfers.

To enable CUDA for co-located `LOCAL_IPC` transport mode:

```bash
# Install NVIDIA driver (skip if already installed — check with `nvidia-smi`)
# Use `apt-cache search nvidia-driver` to list available versions.
# Install using the driver series number (e.g. nvidia-driver-525, nvidia-driver-535, nvidia-driver-545).
# Do NOT supply a patch-level version number like 590.48.01 — use only the series number.
# The driver version must be compatible with your CUDA Toolkit — CUDA 12.x requires driver 525+.
sudo apt-get install -y nvidia-driver-<driver-series>
sudo reboot
```

```bash
# Install CUDA Toolkit (example for Ubuntu 22.04)
# See https://developer.nvidia.com/cuda-downloads for the latest version and installer options.
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit
```

Verify the install with `nvidia-smi` (driver) and `nvcc --version` (toolkit). See the [CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/) for driver/toolkit version requirements.

#### Build

From the `client/` directory:

```bash
source .venv/bin/activate
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$(which python3) .
cmake --build build -j$(nproc)
```

The configure step prints a summary of detected features:

```
=== Digital Twin Client Build Configuration ===
  CUDA:       YES
  Compiler:   GNU
  Platform:   Linux
===============================================
```

#### Install

From the `client/` directory:

```bash
sudo cmake --install build
```

Then `import aodt_client` and `import aodt_client.config` work from anywhere without `PYTHONPATH`. (The config builder is `aodt_client.config` in installed layouts; the top-level `_config` module only exists in `PYTHONPATH`-based development builds.)

#### Build a pip-installable wheel

This builds your *own* wheel from the local source tree — it is separate from `pip install aodt_client` above, which downloads a prebuilt wheel from the registry and needs no build at all. Build a local wheel when developing packaging changes or testing unmerged client code as a wheel.

With the prerequisites above installed:

```bash
pip install build
python -m build --wheel                    # → dist/aodt_client-*.whl
pip install dist/aodt_client-*.whl  # building does not install — this step does
```

A wheel built this way runs only on a system matching the one that built it. For portable wheels that work across systems, install the published package with pip as described above.

#### Example

All commands below assume you are in the `client/` directory.

Python — works after any one of: `pip install aodt_client` (wheel), `pip install dist/*.whl` (locally built wheel), or `sudo cmake --install build`:

```bash
python3 examples/example_client.py --help
```

For development without installing anything (uses the build tree directly):

```bash
source .venv/bin/activate
export PYTHONPATH=build/:build/config/
python3 examples/example_client.py --help
```

`--help` confirms that the `aodt_client` module imports correctly. Running a scenario requires a running worker; see the [Verify Installation](https://docs.nvidia.com/aerial/aodt/verify-installation) guide.

C++:

```bash
./build/dt_client_example localhost:50051
```

### WSL2

#### Prerequisites

From the `client/` directory inside WSL2:

```bash
sudo apt-get update
sudo apt-get install -y cmake protobuf-compiler-grpc libgrpc++-dev pkg-config python3-dev python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install pybind11 pyyaml omegaconf pytest numpy 'pyiceberg[pyarrow,s3fs]' duckdb pandas
```

No WSL2-specific transport setup is required beyond normal network reachability to the server address used by the client.

#### Build

From the `client/` directory inside WSL2:

```bash
source .venv/bin/activate
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$(which python3) .
cmake --build build -j$(nproc)
```

#### Example

All commands below assume you are in the `client/` directory.

```bash
source .venv/bin/activate
export PYTHONPATH=build/:build/config/
python3 examples/example_client.py --help
```

### macOS

#### Prerequisites

```bash
brew install grpc protobuf cmake pkg-config
python3 -m venv .venv
source .venv/bin/activate
pip3 install pybind11 pyyaml omegaconf pytest numpy 'pyiceberg[pyarrow,s3fs]' duckdb pandas
```

#### Build

From the `client/` directory:

```bash
source .venv/bin/activate
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$(which python3) .
cmake --build build -j$(sysctl -n hw.ncpu)
```

#### Example

All commands below assume you are in the `client/` directory.

```bash
source .venv/bin/activate
export PYTHONPATH=build/:build/config/
python3 examples/example_client.py --help
```

macOS uses gRPC for both request/control APIs and remote memory transfer. CUDA IPC and `LOCAL_IPC` mode are not supported.

### Windows (MSVC)

#### Prerequisites

- **Visual Studio 2022** with the "Desktop development with C++" workload, or **Visual C++ Build Tools** from https://visualstudio.microsoft.com/visual-cpp-build-tools/ (select "C++ build tools")
- **CMake** from https://cmake.org/download/ (check "Add CMake to system PATH" during install)
- **Git** from https://git-scm.com/download/win

Install vcpkg and C++ dependencies:

```
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg
```

Bootstrap (run one depending on your terminal):

```
.\bootstrap-vcpkg.bat          # PowerShell / Command Prompt
./bootstrap-vcpkg.sh           # Git Bash / WSL
```

Install dependencies (includes Python 3 and pybind11):

```
.\vcpkg install grpc protobuf yaml-cpp pybind11
```

Set up Python. vcpkg installs its own Python — the built Python modules are only compatible with this Python, not a separately installed one. Enable pip and install Python packages:

```
<vcpkg-root>\installed\x64-windows\tools\python3\python.exe -m ensurepip --upgrade
<vcpkg-root>\installed\x64-windows\tools\python3\python.exe -m pip install pyyaml omegaconf pytest numpy 'pyiceberg[pyarrow,s3fs]' duckdb pandas
```

Add vcpkg's Python to PATH for convenience:

```
$env:PATH = "<vcpkg-root>\installed\x64-windows\tools\python3;<vcpkg-root>\installed\x64-windows\tools\python3\Scripts;$env:PATH"
```

#### Build

From the `client/` directory:

```
cmake -B build -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>\scripts\buildsystems\vcpkg.cmake -DCMAKE_PREFIX_PATH=<vcpkg-root>\installed\x64-windows .
cmake --build build --config Release
```

#### Example

```
$env:PATH = "..\vcpkg\installed\x64-windows\tools\python3;$env:PATH"; $env:PYTHONPATH = "build\Release;build\config\Release"; python examples\example_client.py --help
```

Windows uses gRPC for both request/control APIs and remote memory transfer. CUDA IPC and `LOCAL_IPC` mode are not supported.

## Config Builder Documentation

The `config/` module includes Sphinx documentation covering the configuration
builder API, quickstart guide, and advanced features. The RST sources live in
`config/docs/` and are synced into the unified docs site at `docs/config/`.

Build the full documentation site from the repository root:

```bash
sphinx-build docs docs/_build/html
```

Then open `docs/_build/html/config/index.html` in a browser.

## Tests

Run local tests (no server required):

```bash
bash tests/mr_tests.sh
```

Or using the CI container to match the exact CI environment (run from the repo root):

```bash
./client/container/run.sh bash -ex client/tests/mr_tests.sh
```

This builds all targets and runs config unit tests and Python import smoke tests.

## Container

See [container/README.md](container/README.md) for building and running the development container.
