# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Generated from container/asim_gis_recipe.py.
# Regenerate: ./container/regen-dockerfile.sh (from the gis/ directory)
# Build from the gis/ directory: docker build -t aodt-gis .

FROM nvcr.io/nvidia/base/ubuntu:noble-20260810

ENV PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update -y && \
    apt-get upgrade -y && \
    rm -rf /var/lib/apt/lists/*

RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cmake \
        curl \
        git \
        git-lfs \
        hdf5-tools \
        libbz2-dev \
        libcurl4-openssl-dev \
        libexpat1-dev \
        libglu1-mesa \
        libsqlite3-dev \
        libstb-dev \
        libxerces-c-dev \
        openjdk-21-jre-headless \
        python3-dev \
        python3-pip \
        sqlite3 \
        unzip \
        wget \
        zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --ignore-installed pip

RUN wget https://github.com/Gaia3D/mago-3d-tiler/releases/download/v1.15.4/mago-3d-tiler-1.15.4.jar -O /opt/mago-3d-tiler.jar && \
    echo "e83b961d122762cf03e57795723fb6d79c452a01d3beb1e382d34c7d39733a40  /opt/mago-3d-tiler.jar" | sha256sum -c -

RUN mkdir -p /opt/lwjgl-arm64-natives && \
    if [ "$(uname -m)" != aarch64 ]; then echo "skip ARM64 LWJGL natives on $(uname -m)"; exit 0; fi && \
    ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-3.3.6-natives-linux-arm64.jar https://repo1.maven.org/maven2/org/lwjgl/lwjgl/3.3.6/lwjgl-3.3.6-natives-linux-arm64.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-3.3.6-natives-linux-arm64.jar https://maven-central.storage-download.googleapis.com/maven2/org/lwjgl/lwjgl/3.3.6/lwjgl-3.3.6-natives-linux-arm64.jar ) && \
    echo "07643ee5e95635b710715b41900c2a05c3f08c74be9309ba0763e31431bfad3b  /tmp/lwjgl-3.3.6-natives-linux-arm64.jar" | sha256sum -c - && \
    unzip -q /tmp/lwjgl-3.3.6-natives-linux-arm64.jar -d /tmp/lwjgl-extract && \
    find /tmp/lwjgl-extract -name "*.so" -exec cp {} /opt/lwjgl-arm64-natives/ \; && \
    rm -rf /tmp/lwjgl-3.3.6-natives-linux-arm64.jar /tmp/lwjgl-extract && \
    ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-assimp-3.3.6-natives-linux-arm64.jar https://repo1.maven.org/maven2/org/lwjgl/lwjgl-assimp/3.3.6/lwjgl-assimp-3.3.6-natives-linux-arm64.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-assimp-3.3.6-natives-linux-arm64.jar https://maven-central.storage-download.googleapis.com/maven2/org/lwjgl/lwjgl-assimp/3.3.6/lwjgl-assimp-3.3.6-natives-linux-arm64.jar ) && \
    echo "609bcf9c23a6ad7e0841724af1fbdeaf02076cd1a69e61e01f4dda84171a4895  /tmp/lwjgl-assimp-3.3.6-natives-linux-arm64.jar" | sha256sum -c - && \
    unzip -q /tmp/lwjgl-assimp-3.3.6-natives-linux-arm64.jar -d /tmp/lwjgl-extract && \
    find /tmp/lwjgl-extract -name "*.so" -exec cp {} /opt/lwjgl-arm64-natives/ \; && \
    rm -rf /tmp/lwjgl-assimp-3.3.6-natives-linux-arm64.jar /tmp/lwjgl-extract && \
    ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-opengl-3.3.6-natives-linux-arm64.jar https://repo1.maven.org/maven2/org/lwjgl/lwjgl-opengl/3.3.6/lwjgl-opengl-3.3.6-natives-linux-arm64.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-opengl-3.3.6-natives-linux-arm64.jar https://maven-central.storage-download.googleapis.com/maven2/org/lwjgl/lwjgl-opengl/3.3.6/lwjgl-opengl-3.3.6-natives-linux-arm64.jar ) && \
    echo "5bb6b9052f40df5d62fb43f06561b82307e4d50c48ab596ef73b9b2a59c446c1  /tmp/lwjgl-opengl-3.3.6-natives-linux-arm64.jar" | sha256sum -c - && \
    unzip -q /tmp/lwjgl-opengl-3.3.6-natives-linux-arm64.jar -d /tmp/lwjgl-extract && \
    find /tmp/lwjgl-extract -name "*.so" -exec cp {} /opt/lwjgl-arm64-natives/ \; && \
    rm -rf /tmp/lwjgl-opengl-3.3.6-natives-linux-arm64.jar /tmp/lwjgl-extract && \
    ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-stb-3.3.6-natives-linux-arm64.jar https://repo1.maven.org/maven2/org/lwjgl/lwjgl-stb/3.3.6/lwjgl-stb-3.3.6-natives-linux-arm64.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-stb-3.3.6-natives-linux-arm64.jar https://maven-central.storage-download.googleapis.com/maven2/org/lwjgl/lwjgl-stb/3.3.6/lwjgl-stb-3.3.6-natives-linux-arm64.jar ) && \
    echo "2779aa72293cbb10db0049edf4eca57abae1a0d87beeb66ce092830dd4e7d1a5  /tmp/lwjgl-stb-3.3.6-natives-linux-arm64.jar" | sha256sum -c - && \
    unzip -q /tmp/lwjgl-stb-3.3.6-natives-linux-arm64.jar -d /tmp/lwjgl-extract && \
    find /tmp/lwjgl-extract -name "*.so" -exec cp {} /opt/lwjgl-arm64-natives/ \; && \
    rm -rf /tmp/lwjgl-stb-3.3.6-natives-linux-arm64.jar /tmp/lwjgl-extract && \
    ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-glfw-3.3.6-natives-linux-arm64.jar https://repo1.maven.org/maven2/org/lwjgl/lwjgl-glfw/3.3.6/lwjgl-glfw-3.3.6-natives-linux-arm64.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-glfw-3.3.6-natives-linux-arm64.jar https://maven-central.storage-download.googleapis.com/maven2/org/lwjgl/lwjgl-glfw/3.3.6/lwjgl-glfw-3.3.6-natives-linux-arm64.jar ) && \
    echo "6a108ac764f88e0fc5b3c7de21227e7db123b1b27be531a93afb5954db4efa3f  /tmp/lwjgl-glfw-3.3.6-natives-linux-arm64.jar" | sha256sum -c - && \
    unzip -q /tmp/lwjgl-glfw-3.3.6-natives-linux-arm64.jar -d /tmp/lwjgl-extract && \
    find /tmp/lwjgl-extract -name "*.so" -exec cp {} /opt/lwjgl-arm64-natives/ \; && \
    rm -rf /tmp/lwjgl-glfw-3.3.6-natives-linux-arm64.jar /tmp/lwjgl-extract && \
    ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-ktx-3.3.6-natives-linux-arm64.jar https://repo1.maven.org/maven2/org/lwjgl/lwjgl-ktx/3.3.6/lwjgl-ktx-3.3.6-natives-linux-arm64.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/lwjgl-ktx-3.3.6-natives-linux-arm64.jar https://maven-central.storage-download.googleapis.com/maven2/org/lwjgl/lwjgl-ktx/3.3.6/lwjgl-ktx-3.3.6-natives-linux-arm64.jar ) && \
    echo "cd4cf98b4eca4d7f0b4cce46e636ac5a285169263a780a83dc3b1b303aa91f67  /tmp/lwjgl-ktx-3.3.6-natives-linux-arm64.jar" | sha256sum -c - && \
    unzip -q /tmp/lwjgl-ktx-3.3.6-natives-linux-arm64.jar -d /tmp/lwjgl-extract && \
    find /tmp/lwjgl-extract -name "*.so" -exec cp {} /opt/lwjgl-arm64-natives/ \; && \
    rm -rf /tmp/lwjgl-ktx-3.3.6-natives-linux-arm64.jar /tmp/lwjgl-extract

COPY container/patch_aircompressor.py /tmp/patch_aircompressor.py

RUN ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/aircompressor-2.0.3.jar https://repo1.maven.org/maven2/io/airlift/aircompressor/2.0.3/aircompressor-2.0.3.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/aircompressor-2.0.3.jar https://maven-central.storage-download.googleapis.com/maven2/io/airlift/aircompressor/2.0.3/aircompressor-2.0.3.jar ) && \
    echo "b86bb66f610079e0bf790d62e2ff68853eb0dc4748a6d68ae28bce92b68094aa  /tmp/aircompressor-2.0.3.jar" | sha256sum -c - && \
    python3 /tmp/patch_aircompressor.py /opt/mago-3d-tiler.jar /tmp/aircompressor-2.0.3.jar && \
    rm /tmp/aircompressor-2.0.3.jar /tmp/patch_aircompressor.py

COPY container/patch_jackson.py /tmp/patch_jackson.py

RUN ( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/jackson-databind-2.21.4.jar https://repo1.maven.org/maven2/com/fasterxml/jackson/core/jackson-databind/2.21.4/jackson-databind-2.21.4.jar || curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o /tmp/jackson-databind-2.21.4.jar https://maven-central.storage-download.googleapis.com/maven2/com/fasterxml/jackson/core/jackson-databind/2.21.4/jackson-databind-2.21.4.jar ) && \
    echo "3888e9e69ab66fbacaacc9aea0e9ffbf15368288e4aca468b024dba11c09fbf9  /tmp/jackson-databind-2.21.4.jar" | sha256sum -c - && \
    python3 /tmp/patch_jackson.py /opt/mago-3d-tiler.jar /tmp/jackson-databind-2.21.4.jar && \
    rm /tmp/jackson-databind-2.21.4.jar /tmp/patch_jackson.py

RUN mkdir -p /usr/src/OpenUSD && \
    cd /usr/src/OpenUSD && \
    git init -q && \
    git fetch -q --depth 1 https://github.com/PixarAnimationStudios/OpenUSD.git 9b0c13b2efa6233c8a4a4af411833628c5435bde && \
    git checkout -q FETCH_HEAD

RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        libglu1-mesa-dev \
        libtiff-dev \
        mesa-common-dev && \
    rm -rf /var/lib/apt/lists/*

RUN cd /usr/src/OpenUSD && \
    python3 build_scripts/build_usd.py /usr/local/OpenUSD --no-imaging --no-materialx --no-examples --no-tools --no-tutorials -v

RUN pip3 --no-cache-dir install --break-system-packages 'dracopy>=1.0,<2.0' 'numpy==2.2.6' 'pillow==13.0.0' 'pyproj==3.7.1' 'pytest==8.4.1' 'pyyaml>=6.0' 'rasterio==1.4.4' 'requests==2.32.4' 'ruff>=0.4' 'scipy==1.15.3' 's2sphere>=0.2.5' 'shapely>=2.0' 'temporalio==1.23' 'omegaconf>=2.3' 'boto3>=1.28' 'osmium>=4.0' 'pytest-asyncio>=1.0'

COPY container/install_proj_grids.py /tmp/install_proj_grids.py

RUN python3 /tmp/install_proj_grids.py && \
    rm /tmp/install_proj_grids.py

ENV PROJ_NETWORK=ON \
    PYTHONPATH=/usr/local/OpenUSD/lib/python:/src/aodt_gis/build/src/python:/src/aodt_gis/src/python

RUN usermod -l aerial ubuntu && \
    groupmod -n aerial ubuntu && \
    usermod -d /home/aerial -m aerial && \
    case "$(uname -m)" in x86_64) GO_ARCH=amd64 ;; aarch64) GO_ARCH=arm64 ;; *) echo "Unsupported architecture for Go: $(uname -m)" >&2; exit 1 ;; esac && curl -fsSL https://go.dev/dl/go1.27.1.linux-${GO_ARCH}.tar.gz -o /tmp/go.tar.gz && \
    case "$(uname -m)" in x86_64) echo "63d339f0da5ab53635a56f2490a7984dfe12dfcff22ad749f63edaf590168445  /tmp/go.tar.gz" | sha256sum -c - ;; aarch64) echo "3450b45a3f9ee8568792736a5c5e70a1f2e9b36c35a8f74958c03e51d7d92bec  /tmp/go.tar.gz" | sha256sum -c - ;; *) echo "No SHA256 hash for $(uname -m), aborting" >&2; exit 1 ;; esac && \
    tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz && \
    GOPATH=/tmp/go-build GOFLAGS=-trimpath /usr/local/go/bin/go install github.com/boxboat/fixuid@v0.6.0 && \
    cp /tmp/go-build/bin/fixuid /usr/local/bin/fixuid && \
    rm -rf /tmp/go-build /usr/local/go && \
    chown root:root /usr/local/bin/fixuid && \
    chmod 4755 /usr/local/bin/fixuid && \
    mkdir -p /etc/fixuid && \
    printf 'user: aerial\ngroup: aerial\npaths:\n  - /src/aodt_gis\n  - /home/aerial\n' > /etc/fixuid/config.yml && \
    mkdir -p /src/aodt_gis && chown aerial:aerial /src/aodt_gis

USER root

COPY CMakeLists.txt pyproject.toml README.md mr_tests.sh /src/aodt_gis/

COPY src /src/aodt_gis/src

COPY tests /src/aodt_gis/tests

COPY samples /src/aodt_gis/samples

COPY examples /src/aodt_gis/examples

COPY images /src/aodt_gis/images

COPY container/install_proj_grids.py /src/aodt_gis/container/install_proj_grids.py

RUN chmod +x /src/aodt_gis/mr_tests.sh && \
    mkdir -p /src/aodt_gis/data && \
    cd /src/aodt_gis && \
    cmake -Bbuild && \
    JOBS=$(nproc) && \
    if [ "$JOBS" -gt 4 ]; then JOBS=4; fi && \
    cmake --build build -j"$JOBS" && \
    ldconfig

RUN pip3 install --no-cache-dir --break-system-packages "setuptools>=61" wheel && \
    cd /src/aodt_gis && PYTHONPATH= pip3 install --no-cache-dir --break-system-packages --no-build-isolation --no-deps .

RUN chown -R aerial:aerial /src/aodt_gis

ENTRYPOINT ["fixuid", "-q"]

CMD ["bash"]

WORKDIR /src/aodt_gis

USER aerial


