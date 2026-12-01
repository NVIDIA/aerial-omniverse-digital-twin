# NVIDIA Aerial Omniverse Digital Twin (AODT)

## Overview

NVIDIA Aerial™ Omniverse™ Digital Twin (AODT) is a GPU-accelerated, physics-based simulation platform for radio propagation in large, detailed 3D environments.
At its core is a high-fidelity electromagnetic (EM) solver that uses ray tracing to model how radio signals interact with the physical world: reflection, wall transmission, diffraction, diffuse scattering and vegetation attenuation. It accounts for realistic geometry built from detailed geospatial data covering buildings, terrain and vegetation, along with material properties, which can be calibrated from field measurements.

The solver computes site-specific channel responses (CIR/CFR) for thousands of links, including moving users. A single scene can span from one site to several square kilometers of a city. The solver runs headless behind a gRPC API, so planning tools, test-and-measurement systems and AI/ML pipelines can integrate it directly.

Engineers and researchers use AODT to:

- Generate physically accurate, site-specific channel data for training and validating AI/ML models
- Calibrate a digital twin of a real network to measurements, then study coverage and propagation for new sites, frequency bands and antenna configurations
- Evaluate antenna, beamforming and deployment choices before going to the field
- Connect channel simulations to link-level and system-level wireless stacks, including 5G and 6G RAN, for end-to-end studies

## Client

The client provides C++ and Python libraries for configuring and running AODT simulations over gRPC, with support for Linux, macOS, and Windows client workflows. Examples, build instructions, dependencies, usage, and tests are documented in [`client/README.md`](client/README.md).

## Worker

The worker runs the AODT Digital Twin simulation service using Docker Compose. Setup instructions and runtime requirements are documented in [`deploy/README.md`](deploy/README.md).

## Container

A Docker-based development environment with client build/test prerequisites pre-installed, primarily supported on Linux hosts. See [`client/container/README.md`](client/container/README.md).

## Viewer

The viewer visualizes AODT simulations in a 3D geospatial interface. Setup, usage, and development instructions are documented in [`viewer/README.md`](viewer/README.md).

## License

This repository is licensed under Apache-2.0; see [`LICENSE`](LICENSE). The `aodt_client` Python wheels carry the notices for the third-party components compiled into or vendored with them in [`client/THIRD_PARTY_NOTICES.txt`](client/THIRD_PARTY_NOTICES.txt).

### Third-party source

The repository contains no third-party source tree: the build fetches its third-party dependencies when it is
configured.

`sim/src/mobility/lib/helper_math.h` is a modified copy of `Common/helper_math.h` from the
[NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples), under the BSD-3-Clause license stated in the file.

### Third-party data

The demo map `resource/demo_tokyo_map.zip` includes third-party geospatial data (OpenStreetMap, Project PLATEAU). Its
sources, licenses and the credits they require are listed in [`ATTRIBUTION.rst`](ATTRIBUTION.rst).

### Retrieved materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those
retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and
licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use
case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties
regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences
from your use or inability to use this software or any retrieved materials. Use this software and the retrieved
materials at your own risk.

## NVIDIA AI Aerial™

NVIDIA Aerial™ Omniverse Digital Twin (AODT) is a part of [NVIDIA AI Aerial™](https://developer.nvidia.com/industries/telecommunications/ai-aerial), a portfolio of accelerated computing platforms, software and tools to build, train, simulate, and deploy AI-native wireless networks. Learn more in [AI Aerial™ Documentation](https://docs.nvidia.com/aerial/index.html).

The following AI Aerial™ software is available as open source:

- NVIDIA Aerial™ Omniverse Digital Twin (this repository)
- [NVIDIA Aerial™ CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
- [NVIDIA Aerial™ Framework](https://github.com/NVIDIA/aerial-framework)
- [NVIDIA AI Aerial™ Sample Applications](https://github.com/NVIDIA/aerial-sample-apps)

Visit the [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program) for software releases, 6G events and technical training for AI Aerial™.
