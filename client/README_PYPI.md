# aodt_client

NVIDIA Aerial™ Omniverse Digital Twin (AODT) is a collection of frameworks and software tools for next-generation digital twins, enabling cutting-edge research and development of 5G and 6G wireless systems.

This package is the Python client for configuring and running AODT simulations over gRPC, with support for Linux, macOS, and Windows client workflows.
Examples, usage, and the C++ client library are documented in the [AODT documentation](https://docs.nvidia.com/aerial/aodt).

The client and shared configuration or allocation-buffer objects are not generally thread-safe. Use them from one thread at a time, or protect shared access with a lock. The documented `cancel_simulation()` call from another thread is supported; it must not wait on a lock held by the operation being cancelled.

```bash
pip install aodt_client
```

```python
import aodt_client
from aodt_client.config import SimConfig
```

Wheels are available for Python 3.11–3.14 and 3.14t on Linux (x86_64 and aarch64), Windows, and macOS.
They bundle the native gRPC and CUDA runtime (Linux) libraries; Python runtime dependencies are installed separately.
On Windows the client needs the Microsoft Visual C++ Redistributable (2015 or later, x64), which most machines already have; if `import aodt_client` fails with "DLL load failed", install it from https://aka.ms/vs/17/release/vc_redist.x64.exe or with `winget install Microsoft.VCRedist.2015+.x64`.
Importing the client on free-threaded Python enables the global interpreter lock (GIL); this is interpreter compatibility, not GIL-free execution.
A running AODT worker is required; when client and worker share a GPU, the client can also use CUDA IPC.

Regular Python installs include DuckDB, Pandas, and Iceberg for persisted-results analysis. Python 3.14t installs only the core client dependencies because DuckDB has no prebuilt wheel for it.

## Documentation

- [AODT documentation](https://docs.nvidia.com/aerial/aodt)
- [Client installation](https://docs.nvidia.com/aerial/aodt/client-installation)
- [Quickstart](https://docs.nvidia.com/aerial/aodt/quickstart)
- [Source code and issues](https://github.com/NVIDIA/aerial-omniverse-digital-twin)

## License

Apache-2.0. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

The LICENSE and the third-party notices (THIRD_PARTY_NOTICES.txt) ship inside the wheel under `dist-info/licenses/`.
