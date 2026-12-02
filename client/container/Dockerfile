# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvidia/cuda:13.1.1-devel-ubuntu24.04

RUN apt-get update -qq && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        cmake build-essential pkg-config git git-lfs curl \
        clang-format \
        libgrpc++-dev libprotobuf-dev protobuf-compiler protobuf-compiler-grpc \
        libucx-dev \
        python3 python3-pip python3-pytest && \
    pip install build twine pybind11 omegaconf fire numpy sphinx sphinx-rtd-theme --quiet --break-system-packages --ignore-installed packaging && \
    rm -rf /var/lib/apt/lists/*

# Rename the existing ubuntu user/group (UID/GID 1000) to aerial
RUN usermod -l aerial ubuntu && \
    groupmod -n aerial ubuntu && \
    usermod -d /home/aerial -m aerial

# Install fixuid so the container user matches the host user (avoids "I have no name!" and file permission issues).
# Pre-built v0.6.0 was compiled with go1.20.7 (40+ CVEs); build from source instead.
RUN case "$(uname -m)" in \
        x86_64) GO_ARCH=amd64 ;; \
        aarch64) GO_ARCH=arm64 ;; \
        *) echo "Unsupported architecture for Go: $(uname -m)" >&2; exit 1 ;; \
    esac && \
    curl -fsSL https://go.dev/dl/go1.27.1.linux-${GO_ARCH}.tar.gz -o /tmp/go.tar.gz && \
    case "$(uname -m)" in \
        x86_64) echo "63d339f0da5ab53635a56f2490a7984dfe12dfcff22ad749f63edaf590168445  /tmp/go.tar.gz" | sha256sum -c - ;; \
        aarch64) echo "3450b45a3f9ee8568792736a5c5e70a1f2e9b36c35a8f74958c03e51d7d92bec  /tmp/go.tar.gz" | sha256sum -c - ;; \
        *) echo "No SHA256 hash for $(uname -m), aborting" >&2; exit 1 ;; \
    esac && \
    tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz && \
    GOPATH=/tmp/go-build GOCACHE=/tmp/go-build/cache GOFLAGS=-trimpath /usr/local/go/bin/go install github.com/boxboat/fixuid@v0.6.0 && \
    cp /tmp/go-build/bin/fixuid /usr/local/bin/fixuid && \
    rm -rf /tmp/go-build /usr/local/go && \
    chmod 4755 /usr/local/bin/fixuid

RUN mkdir -p /etc/fixuid && printf 'user: aerial\ngroup: aerial\n' > /etc/fixuid/config.yml

COPY client/container/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

COPY client /src/client
RUN cd /src/client && cmake -Bbuild -DCMAKE_BUILD_TYPE=Release . && cmake --build build -t install

ENTRYPOINT ["/entrypoint.sh"]
