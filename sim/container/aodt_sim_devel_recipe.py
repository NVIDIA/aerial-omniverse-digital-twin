# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# HPCCM recipe for the AODT development container.
# Mirrors docker/Dockerfile.devel.
#
# Usage (via container/build.sh):
#   hpccm --recipe container/aodt_sim_devel_recipe.py --format docker

Stage0 += baseimage(image='nvcr.io/nvidia/cuda:12.9.1-devel-ubuntu24.04', _distro='ubuntu24')

Stage0 += user(user='root')

# Ubuntu 24.04's system pip refuses installs outside a venv (PEP 668) unless
# told otherwise. This covers every pip invocation for the rest of the build,
# including ones inside vendored installers (e.g. Nsight Systems' own
# nsys_recipe/install.py) that we can't pass --break-system-packages to
# directly.
Stage0 += environment(variables={'PIP_BREAK_SYSTEM_PACKAGES': '1'})

# -- Apt retry config + full upgrade -----------------------------------------
Stage0 += shell(commands=[
    'echo \'Acquire::Retries "3";\' > /etc/apt/apt.conf.d/80-retries',
    'apt-get update -y',
    'apt-get upgrade -y',
    'rm -rf /var/lib/apt/lists/*',
])

# -- CVE-2026-45447: openssl - TLS/SSL vulnerability -------------------------
# Do not hold these packages: later apt installs (e.g. libssl-dev) must track
# the current Ubuntu security version of libssl3.
Stage0 += shell(commands=[
    'apt-get update -y',
    'apt-get install -y --only-upgrade'
    ' openssl'
    ' libssl3',
    'rm -rf /var/lib/apt/lists/*',
])

# -- ClickHouse 24.10.3.21 (installed via official APT repo with GPG) --------
Stage0 += comment('-- ClickHouse 24.10.3.21', reformat=False)
Stage0 += packages(apt=['apt-transport-https', 'ca-certificates', 'gnupg', 'curl'])
Stage0 += shell(commands=[
    'curl -fsSL https://packages.clickhouse.com/rpm/lts/repodata/repomd.xml.key'
    ' | gpg --dearmor -o /usr/share/keyrings/clickhouse-keyring.gpg',
    "echo 'deb [signed-by=/usr/share/keyrings/clickhouse-keyring.gpg]"
    " https://packages.clickhouse.com/deb stable main'"
    ' > /etc/apt/sources.list.d/clickhouse.list',
    'apt-get update -y',
    'DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends'
    ' clickhouse-common-static=24.10.3.21'
    ' clickhouse-client=24.10.3.21'
    ' clickhouse-server=24.10.3.21',
    'rm -rf /var/lib/apt/lists/*',
])

# -- AODT system packages ---------------------------------------------------
Stage0 += comment('-- AODT system packages', reformat=False)
Stage0 += packages(apt=[
    'git',
    'git-lfs',
    'ninja-build',
    'ccache',
    'cmake',
    'python3-venv',
    'python-is-python3',
    'libspatialindex-dev',
    'libxerces-c-dev',
    'proj-bin',
    'libproj-dev',
    'proj-data',
    'osmium-tool',
    'libprotobuf-dev',
    'protobuf-compiler',
    'protobuf-compiler-grpc',
    'libre2-dev',
    'lynx',
    'clang-tidy',
    'clang-format',
    'librange-v3-dev',
    'nlohmann-json3-dev',
    'libzstd-dev',
    'libhdf5-dev',
    # swig + python3-dev: required to build SUMO's libsumo Python extension
    'swig',
    'python3-dev',
    'python3-pip',
    'wget',
])

# Ubuntu 24.04's apt-packaged pip has no RECORD file (Debian strips it
# deliberately), so `pip install --upgrade pip` later — e.g. inside Nsight
# Systems' own installer below — fails with "Cannot uninstall pip: RECORD
# file not found". Replace it with a pip-installed pip now, which does carry
# a RECORD and self-upgrades cleanly.
Stage0 += shell(commands=['python3 -m pip install --ignore-installed pip'])

# -- Nsight Systems CLI (nsys) -----------------------------------------------
NSYS_DEB = 'NsightSystems-linux-cli-public-2025.3.1.90-3582212.deb'
NSYS_URL = f'https://developer.nvidia.com/downloads/assets/tools/secure/nsight-systems/2025_3/{NSYS_DEB}'
# ARM (aarch64) has no matching public CLI .deb; install the arch-native
# package from the CUDA apt repo configured in the base image instead.
NSYS_ARM_VER = '2025.3.2'
Stage0 += comment('-- Nsight Systems CLI (nsys)', reformat=False)
Stage0 += shell(commands=[
    'case "$(uname -m)" in '
    f'x86_64) wget -q {NSYS_URL} && '
    'apt-get update -y && '
    f'apt-get install -y ./{NSYS_DEB} && '
    f'rm {NSYS_DEB} && '
    'rm -rf /var/lib/apt/lists/* && '
    'cp /usr/local/cuda/lib64/libcupti.so /opt/nvidia/nsight-systems-cli/2025.3.1/target-linux-x64/libcupti.so.12.9 && '
    'python3 /opt/nvidia/nsight-systems-cli/2025.3.1/target-linux-x64/python/packages/nsys_recipe/install.py --current ;; '
    'aarch64) apt-get update -y && '
    f'apt-get install -y --no-install-recommends nsight-systems-{NSYS_ARM_VER} && '
    'rm -rf /var/lib/apt/lists/* && '
    f'cp /usr/local/cuda/lib64/libcupti.so /opt/nvidia/nsight-systems/{NSYS_ARM_VER}/target-linux-sbsa-armv8/libcupti.so.12.9 && '
    f'python3 /opt/nvidia/nsight-systems/{NSYS_ARM_VER}/target-linux-sbsa-armv8/python/packages/nsys_recipe/install.py --current ;; '
    '*) echo "Unsupported architecture for Nsight Systems: $(uname -m)" >&2; exit 1 ;; '
    'esac',
])

# -- UCX with CUDA transport (apt packages lack CUDA transports) -----------
UCX_VERSION = '1.20.0'
Stage0 += comment('-- UCX with CUDA transport', reformat=False)
Stage0 += packages(apt=['libibverbs-dev', 'librdmacm-dev', 'libnuma-dev', 'autoconf', 'automake', 'libtool'])
Stage0 += shell(commands=[
    f'curl -fsSL -o /tmp/ucx-{UCX_VERSION}.tar.gz https://github.com/openucx/ucx/releases/download/v{UCX_VERSION}/ucx-{UCX_VERSION}.tar.gz',
    f'tar xzf /tmp/ucx-{UCX_VERSION}.tar.gz -C /tmp',
    f'cd /tmp/ucx-{UCX_VERSION} && ./configure --prefix=/usr --with-cuda=/usr/local/cuda --with-verbs --with-rdmacm --enable-mt --with-doca-gpunetio=no --without-gdrcopy',
    f'cd /tmp/ucx-{UCX_VERSION} && make -j$(nproc)',
    f'cd /tmp/ucx-{UCX_VERSION} && make install',
    f'rm -rf /tmp/ucx-{UCX_VERSION} /tmp/ucx-{UCX_VERSION}.tar.gz',
    'ldconfig',
])

# -- C++ header-only libs (Catch2 v3, tl::expected) ------------------------
Stage0 += comment('-- C++ header-only libs (Catch2 v3, tl::expected)', reformat=False)
Stage0 += shell(commands=[
    # v3.0.1 fails to compile under GCC 13 (Ubuntu 24.04's default) — missing
    # <cstdint> include triggers 'TestCaseProperties'-class errors in
    # catch_test_case_info.cpp/catch_xmlwriter.cpp. v3.16.0 builds cleanly;
    # the test macros/matchers this repo uses have been API-stable since v3.0.
    'git clone --depth 1 --branch v3.16.0 https://github.com/catchorg/Catch2.git /tmp/catch2',
    'cmake -B /tmp/catch2/build /tmp/catch2 -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release',
    'cmake --build /tmp/catch2/build -j$(nproc)',
    'cmake --install /tmp/catch2/build',
    'rm -rf /tmp/catch2',
])
Stage0 += shell(commands=[
    'git clone --depth 1 --branch v1.1.0 https://github.com/TartanLlama/expected.git /tmp/expected',
    'cmake -B /tmp/expected/build /tmp/expected -DEXPECTED_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release',
    'cmake --install /tmp/expected/build',
    'rm -rf /tmp/expected',
])

# -- pybind11 (CMake package, for the find_package(pybind11) calls) --
# Most of the codebase gets pybind11 via CMake FetchContent instead, so does
# not need this. The find_package(pybind11) calls need pybind11Config.cmake
# from the pip package (no version pin in those calls, so any recent 2.x is
# fine).
Stage0 += pip(packages=['pybind11==2.13.6'], pip='pip3', install_args=['--break-system-packages'])

# -- OpenUSD 24.11 (C++ headers + core libs for simulation and stage handling) --
Stage0 += comment('-- OpenUSD 24.11', reformat=False)
Stage0 += packages(apt=['libtbb-dev'])
Stage0 += shell(commands=[
    'git clone --depth 1 --branch v24.11'
    ' https://github.com/PixarAnimationStudios/OpenUSD.git /tmp/openusd',
    'case "$(uname -m)" in '
    'x86_64) USD_PYTHON_FLAG="--no-python" ;; '
    'aarch64) USD_PYTHON_FLAG="" ;; '
    '*) echo "Unsupported architecture for OpenUSD: $(uname -m)" >&2; exit 1 ;; '
    'esac && '
    'python3 /tmp/openusd/build_scripts/build_usd.py ${USD_PYTHON_FLAG}'
    ' --no-docs --no-tests --no-imaging --no-materialx'
    ' --build-args "-j$(nproc)" /opt/usd',
    'rm -rf /tmp/openusd',
])
Stage0 += environment(variables={
    'USD_INCLUDE_DIR': '/opt/usd/include',
    'USD_LIB_DIR': '/opt/usd/lib',
    'LD_LIBRARY_PATH': '/opt/usd/lib:${LD_LIBRARY_PATH}',
})

# -- SUMO v1_24_0 (mobility simulation) ------------------------------------
Stage0 += comment('-- SUMO v1_24_0', reformat=False)
Stage0 += shell(commands=[
    'cd /usr/share',
    'git clone --branch v1_24_0 --recursive https://github.com/eclipse/sumo.git',
    'cd sumo',
    'git checkout b72eb3fabc806681f8c9048999a33dd8d64092b1',
    'git submodule update --recursive',
    'cmake -B build -D CHECK_OPTIONAL_LIBS=OFF .',
    'cmake --build build -j$(nproc)',
    'cmake --install build',
])
Stage0 += environment(variables={
    'SUMO_HOME': '/usr/share/sumo',
    'PYTHONPATH': '/opt/usd/lib/python:/usr/share/sumo/tools',
})

# -- Python packages (runtime deps) ----------------------------------------
Stage0 += comment('-- Python packages (runtime deps)', reformat=False)
Stage0 += pip(packages=[
    'clickhouse-driver==0.2.9',
    'cuda-python==12.9.0',
    'cupy-cuda12x==13.4.1',
    'pyarrow==23.0.1',
    'orjson==3.11.6',
    'tzlocal==5.3.1',
    'matplotlib==3.10.3',
    'scipy==1.15.3',
    'tensorboard==2.19.0',
    'torch-tb-profiler==0.4.3',
    'torchinfo==1.8.0',
    'trimesh[easy]==4.7.0',
    # 3.3.0 has no Python 3.12 wheel and its sdist build needs pkg_resources,
    # which Ubuntu 24.04's pip build isolation no longer provides implicitly.
    'pyproj==3.7.1',
    'warp-lang==1.12.0',
    'tqdm==4.67.1',
    'gpxpy==1.6.2',
    'nvidia-ml-py==13.595.45',
    'omegaconf==2.3.0',
    'grpcio-tools==1.80.0',
    'protobuf==6.33.5',
    'pydantic==2.12.5',
    'pyiceberg[rest,s3fs,sql-sqlite]==0.11.0',
    'boto3==1.42.49',
    'temporalio==1.23',
], pip='pip3', install_args=['--break-system-packages'])

Stage0 += shell(commands=[
    'case "$(uname -m)" in '
    'x86_64) pip3 install --break-system-packages usd-core==25.8 ;; '
    # ARM has no usd-core wheel; OpenUSD is built from source into
    # /opt/usd/lib/python. Register it on the default sys.path via a .pth so
    # `import pxr` works regardless of PYTHONPATH — same end state as usd-core
    # in site-packages on x86 (and sumolib, which its installer drops there).
    'aarch64) echo "/opt/usd/lib/python" > /usr/local/lib/python3.12/dist-packages/aodt-openusd.pth ;; '
    '*) echo "Unsupported architecture for USD Python bindings: $(uname -m)" >&2; exit 1 ;; '
    'esac',
    # Confirm pxr imports without relying on PYTHONPATH.
    'env -u PYTHONPATH python3 -c "from pxr import Usd"',
])

# -- PyTorch with CUDA 12.9 support (must match base image cuda:12.9.1) ----
Stage0 += shell(commands=[
    'pip3 install --break-system-packages torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129',
    'python3 -c "from pathlib import Path; import torch; print(Path(torch.__file__).parent / \'lib\')" > /etc/ld.so.conf.d/torch.conf',
    'ldconfig',
])

# -- Python packages (dev tools) -------------------------------------------
Stage0 += comment('-- Python packages (dev tools)', reformat=False)
Stage0 += pip(packages=[
    'fire==0.7.0',
    'mypy==1.20.2',
    'black==25.1.0',
    'pytest-asyncio==1.0.0',
    'pytest-benchmark==5.1.0',
    'coverage==7.8.1',
    'pylint==3.3.7',
    'poetry==2.3.4',
    'flake8==7.2.0',
    'flake8-docstrings==1.7.0',
    'pep8-naming==0.15.1',
    'pycodestyle==2.13.0',
    'autopep8==2.3.2',
    'nbsphinx==0.9.7',
    'sphinx-copybutton==0.5.2',
    'sphinx-rtd-theme==3.1.0',
    'myst-parser==4.0.1',
    'nvtx==0.2.11',
    'types-PyYAML==6.0.12.20260408',
], pip='pip3', install_args=['--break-system-packages'])

# -- CUDA stub path ---------------------------------------------------------
# Add versioned libcuda.so.1 symlink so prebuilt binaries that reference
# libcuda.so.1 (e.g. libaerial_emsolver.so) link without warnings on
# machines without GPU drivers installed.
Stage0 += shell(commands=[
    'ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1',
])
Stage0 += environment(variables={
    'LIBRARY_PATH': '/usr/local/cuda/lib64/stubs:${LIBRARY_PATH}',
})

Stage0 += environment(variables={
    'AODT_ASSET_CACHE_DIR': '/tmp/aodt_cache/assets',
    'AODT_MAP_CACHE_DIR': '/tmp/aodt_cache/maps',
    'AODT_SIM_CACHE_DIR': '/tmp/aodt_cache/sims',
})

# -- aerial user + fixuid -----------------------------------------------------
# Ubuntu 24.04 base images ship a pre-created 'ubuntu' user/group at UID/GID
# 1000 (cloud-init convention); rename it to 'aerial' instead of groupadd/
# useradd, which would collide on that GID. Matches client/container/
# Dockerfile's handling of the same base-image change.
# fixuid remaps container UID/GID to the host user at runtime.
# Pre-built v0.6.0 was compiled with go1.20.7 (40+ CVEs); build from source instead.
GO_VERSION = '1.27.1'
_GO_SHA256_AMD64 = '63d339f0da5ab53635a56f2490a7984dfe12dfcff22ad749f63edaf590168445'
_GO_SHA256_ARM64 = '3450b45a3f9ee8568792736a5c5e70a1f2e9b36c35a8f74958c03e51d7d92bec'
Stage0 += comment('-- aerial user + fixuid', reformat=False)
Stage0 += shell(commands=[
    'usermod -l aerial ubuntu',
    'groupmod -n aerial ubuntu',
    'usermod -d /home/aerial -m aerial',
    'case "$(uname -m)" in '
    'x86_64) GO_ARCH=amd64 ;; '
    'aarch64) GO_ARCH=arm64 ;; '
    '*) echo "Unsupported architecture for Go: $(uname -m)" >&2; exit 1 ;; '
    'esac && '
    f'curl -fsSL https://go.dev/dl/go{GO_VERSION}.linux-${{GO_ARCH}}.tar.gz -o /tmp/go.tar.gz',
    f'case "$(uname -m)" in '
    f'x86_64) echo "{_GO_SHA256_AMD64}  /tmp/go.tar.gz" | sha256sum -c - ;; '
    f'aarch64) echo "{_GO_SHA256_ARM64}  /tmp/go.tar.gz" | sha256sum -c - ;; '
    f'*) echo "No SHA256 hash for $(uname -m), aborting" >&2; exit 1 ;; '
    f'esac',
    'tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz',
    'GOPATH=/tmp/go-build GOCACHE=/tmp/go-build/cache GOFLAGS=-trimpath /usr/local/go/bin/go install github.com/boxboat/fixuid@v0.6.0',
    'cp /tmp/go-build/bin/fixuid /usr/local/bin/fixuid',
    'rm -rf /tmp/go-build /usr/local/go',
    'chown root:root /usr/local/bin/fixuid',
    'chmod 4755 /usr/local/bin/fixuid',
    'mkdir -p /etc/fixuid',
    'printf "user: aerial\\ngroup: aerial\\n" > /etc/fixuid/config.yml',
    'mkdir -p /opt/nvidia/aodt_sim && chown aerial:aerial /opt/nvidia/aodt_sim',
])

Stage0 += raw(docker='ENTRYPOINT ["fixuid", "-q", "/opt/nvidia/nvidia_entrypoint.sh"]')
Stage0 += workdir(directory='/opt/nvidia/aodt_sim')
Stage0 += user(user='aerial')
