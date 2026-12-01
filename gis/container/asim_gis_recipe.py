# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""asim_gis image hpccm recipe.

Source of the committed `gis/Dockerfile`. After editing this file, regenerate
from the `gis/` directory:

  hpccm --recipe container/asim_gis_recipe.py --format docker > Dockerfile

Build from the `gis/` directory:

  docker build -t aodt-gis .
"""

Image = stages[0]

Image += baseimage(image='nvcr.io/nvidia/base/ubuntu:noble-20260810', _distro='ubuntu24')

# Ubuntu 24.04's system pip refuses installs outside a venv (PEP 668) unless
# told otherwise. This covers every pip invocation for the rest of the build,
# including ones inside subprocess-spawned build backends that wouldn't
# inherit an explicit --break-system-packages CLI flag.
Image += environment(variables={'PIP_BREAK_SYSTEM_PACKAGES': '1'})

Image += shell(commands=[
    'apt-get update -y', 'apt-get upgrade -y',
    'rm -rf /var/lib/apt/lists/*',
    ])


Image += packages(ospackages=[
    'cmake',
    'curl',
    'libcurl4-openssl-dev',# curl dev
    'git',
    'git-lfs',             # for cloning branches with LFS-tracked test data
    'hdf5-tools',
    'libstb-dev',          # sb_image
    'libxerces-c-dev',     # xerces
    'python3-dev',
    'python3-pip',
    'sqlite3',
    'libsqlite3-dev',
    'unzip',
    'wget',
    'libglu1-mesa',       # pycitygml
    'openjdk-21-jre-headless',
    'zlib1g-dev',         # osm3d / libosmium
    'libbz2-dev',         # osm3d / libosmium
    'libexpat1-dev',      # osm3d / libosmium
    ])

# Ubuntu 24.04's apt-packaged pip has no RECORD file (Debian strips it
# deliberately), so a later `pip install --upgrade pip` — e.g. inside some
# vendored build script — fails with "Cannot uninstall pip: RECORD file not
# found". Replace it with a pip-installed pip now, which does carry a RECORD
# and self-upgrades cleanly.
Image += shell(commands=['python3 -m pip install --ignore-installed pip'])

_MAGO_TILER_SHA256 = 'e83b961d122762cf03e57795723fb6d79c452a01d3beb1e382d34c7d39733a40'
Image += shell(commands=[
    'wget https://github.com/Gaia3D/mago-3d-tiler/releases/download/v1.15.4/mago-3d-tiler-1.15.4.jar -O /opt/mago-3d-tiler.jar',
    f'echo "{_MAGO_TILER_SHA256}  /opt/mago-3d-tiler.jar" | sha256sum -c -',
])

def _maven_get(relpath, dest):
    """Download from Maven Central, fall back to the Google mirror; retry 429s."""
    primary = f'https://repo1.maven.org/maven2/{relpath}'
    mirror = f'https://maven-central.storage-download.googleapis.com/maven2/{relpath}'
    return (
        f'( curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o {dest} {primary} '
        f'|| curl -fL --retry 8 --retry-delay 5 --retry-all-errors -o {dest} {mirror} )'
    )


# Mago bundles LWJGL with only x64 natives. ARM64 .so files are fetched only
# when building aarch64; unzip "*.so" is a non-zero no-op on amd64 (exit 8).
_LWJGL_VER = '3.3.6'
_LWJGL_ARM64_MODULES = {
    'lwjgl':         '07643ee5e95635b710715b41900c2a05c3f08c74be9309ba0763e31431bfad3b',
    'lwjgl-assimp':  '609bcf9c23a6ad7e0841724af1fbdeaf02076cd1a69e61e01f4dda84171a4895',
    'lwjgl-opengl':  '5bb6b9052f40df5d62fb43f06561b82307e4d50c48ab596ef73b9b2a59c446c1',
    'lwjgl-stb':     '2779aa72293cbb10db0049edf4eca57abae1a0d87beeb66ce092830dd4e7d1a5',
    'lwjgl-glfw':    '6a108ac764f88e0fc5b3c7de21227e7db123b1b27be531a93afb5954db4efa3f',
    'lwjgl-ktx':     'cd4cf98b4eca4d7f0b4cce46e636ac5a285169263a780a83dc3b1b303aa91f67',
}
_LWJGL_ARM64_CMDS = [
    'mkdir -p /opt/lwjgl-arm64-natives',
    'if [ "$(uname -m)" != aarch64 ]; then echo "skip ARM64 LWJGL natives on $(uname -m)"; exit 0; fi',
]
for _mod, _sha in _LWJGL_ARM64_MODULES.items():
    _jar = f'{_mod}-{_LWJGL_VER}-natives-linux-arm64.jar'
    _rel = f'org/lwjgl/{_mod}/{_LWJGL_VER}/{_jar}'
    _LWJGL_ARM64_CMDS += [
        _maven_get(_rel, f'/tmp/{_jar}'),
        f'echo "{_sha}  /tmp/{_jar}" | sha256sum -c -',
        f'unzip -q /tmp/{_jar} -d /tmp/lwjgl-extract',
        f'find /tmp/lwjgl-extract -name "*.so" -exec cp {{}} /opt/lwjgl-arm64-natives/ \\;',
        f'rm -rf /tmp/{_jar} /tmp/lwjgl-extract',
    ]
Image += shell(commands=_LWJGL_ARM64_CMDS)

# GHSA-vx9q-rhv9-3jvg / CVE-2025-67721: replace mago's bundled aircompressor 0.27 with 2.0.3.
Image += copy(src='container/patch_aircompressor.py', dest='/tmp/patch_aircompressor.py')
_AIRCOMPRESSOR_SHA256 = 'b86bb66f610079e0bf790d62e2ff68853eb0dc4748a6d68ae28bce92b68094aa'
Image += shell(commands=[
    _maven_get(
        'io/airlift/aircompressor/2.0.3/aircompressor-2.0.3.jar',
        '/tmp/aircompressor-2.0.3.jar',
    ),
    f'echo "{_AIRCOMPRESSOR_SHA256}  /tmp/aircompressor-2.0.3.jar" | sha256sum -c -',
    'python3 /tmp/patch_aircompressor.py /opt/mago-3d-tiler.jar /tmp/aircompressor-2.0.3.jar',
    'rm /tmp/aircompressor-2.0.3.jar /tmp/patch_aircompressor.py',
])

# GHSA-j3rv-43j4-c7qm, GHSA-rmj7-2vxq-3g9f: replace mago's bundled jackson-databind 2.19.0 with 2.21.4.
Image += copy(src='container/patch_jackson.py', dest='/tmp/patch_jackson.py')
_JACKSON_DATABIND_SHA256 = '3888e9e69ab66fbacaacc9aea0e9ffbf15368288e4aca468b024dba11c09fbf9'
Image += shell(commands=[
    _maven_get(
        'com/fasterxml/jackson/core/jackson-databind/2.21.4/jackson-databind-2.21.4.jar',
        '/tmp/jackson-databind-2.21.4.jar',
    ),
    f'echo "{_JACKSON_DATABIND_SHA256}  /tmp/jackson-databind-2.21.4.jar" | sha256sum -c -',
    'python3 /tmp/patch_jackson.py /opt/mago-3d-tiler.jar /tmp/jackson-databind-2.21.4.jar',
    'rm /tmp/jackson-databind-2.21.4.jar /tmp/patch_jackson.py',
])

# Pinned by commit rather than tag; tags can be repointed upstream.
OPENUSD_COMMIT = '9b0c13b2efa6233c8a4a4af411833628c5435bde'
Image += shell(commands=[
    'mkdir -p /usr/src/OpenUSD',
    'cd /usr/src/OpenUSD',
    'git init -q',
    f'git fetch -q --depth 1 https://github.com/PixarAnimationStudios/OpenUSD.git {OPENUSD_COMMIT}',
    'git checkout -q FETCH_HEAD',
    ])

Image += packages(ospackages=[
    'build-essential',    # OpenUSD and cmake build
    'libglu1-mesa-dev',   # glu.h
    'mesa-common-dev',    # glu.h
    'libtiff-dev',        # PROJ dependency
    ])

Image += shell(commands=[
    'cd /usr/src/OpenUSD',
    'python3 build_scripts/build_usd.py /usr/local/OpenUSD --no-imaging --no-materialx --no-examples --no-tools --no-tutorials -v',
    ])

# shell() not pip(): single-quotes version specifiers so < > aren't interpreted as redirections.
_pip_packages = [
    'dracopy>=1.0,<2.0',
    'numpy==2.2.6',
    'pillow==13.0.0',
    'pyproj==3.7.1',
    'pytest==8.4.1',
    'pyyaml>=6.0',
    'rasterio==1.4.4',
    'requests==2.32.4',
    'ruff>=0.4',
    'scipy==1.15.3',
    's2sphere>=0.2.5',
    'shapely>=2.0',
    'temporalio==1.23',
    'omegaconf>=2.3',
    'boto3>=1.28',
    'osmium>=4.0',
    'pytest-asyncio>=1.0',
]
Image += shell(commands=[
    "pip3 --no-cache-dir install --break-system-packages " + " ".join(f"'{p}'" for p in _pip_packages),
])

# Bundle common PROJ geoid grids for offline vertical-datum transforms; missing grids fetched via PROJ_NETWORK.
Image += copy(src='container/install_proj_grids.py', dest='/tmp/install_proj_grids.py')
Image += shell(commands=[
    'python3 /tmp/install_proj_grids.py',
    'rm /tmp/install_proj_grids.py',
])

Image += environment(variables={
    'PYTHONPATH': "/usr/local/OpenUSD/lib/python:/src/aodt_gis/build/src/python:/src/aodt_gis/src/python",
    'PROJ_NETWORK': 'ON',
})

# fixuid remaps container UID/GID to the host user at runtime.
# Pre-built v0.6.0 was compiled with go1.20.7 (40+ CVEs); build from source instead.
GO_VERSION = '1.27.1'
_GO_SHA256_AMD64 = '63d339f0da5ab53635a56f2490a7984dfe12dfcff22ad749f63edaf590168445'
_GO_SHA256_ARM64 = '3450b45a3f9ee8568792736a5c5e70a1f2e9b36c35a8f74958c03e51d7d92bec'
Image += shell(commands=[
    # The base image ships a pre-created 'ubuntu' user/group at UID/GID 1000
    # (cloud-init convention); rename it to 'aerial' instead of addgroup/
    # adduser, which would collide on that GID.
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
    'GOPATH=/tmp/go-build GOFLAGS=-trimpath /usr/local/go/bin/go install github.com/boxboat/fixuid@v0.6.0',
    'cp /tmp/go-build/bin/fixuid /usr/local/bin/fixuid',
    'rm -rf /tmp/go-build /usr/local/go',
    'chown root:root /usr/local/bin/fixuid',
    'chmod 4755 /usr/local/bin/fixuid',
    'mkdir -p /etc/fixuid',
    "printf 'user: aerial\\ngroup: aerial\\npaths:\\n  - /src/aodt_gis\\n  - /home/aerial\\n' > /etc/fixuid/config.yml",
    'mkdir -p /src/aodt_gis && chown aerial:aerial /src/aodt_gis',
])

Image += raw(docker='USER root')
Image += raw(docker='COPY CMakeLists.txt pyproject.toml README.md mr_tests.sh /src/aodt_gis/')
# One COPY per directory; a multi-source COPY of directories flattens their contents.
Image += raw(docker='COPY src /src/aodt_gis/src')
Image += raw(docker='COPY tests /src/aodt_gis/tests')
Image += raw(docker='COPY samples /src/aodt_gis/samples')
Image += raw(docker='COPY examples /src/aodt_gis/examples')
Image += raw(docker='COPY images /src/aodt_gis/images')
Image += raw(docker='COPY container/install_proj_grids.py /src/aodt_gis/container/install_proj_grids.py')

Image += shell(commands=[
    'chmod +x /src/aodt_gis/mr_tests.sh',
    'mkdir -p /src/aodt_gis/data',
    'cd /src/aodt_gis',
    'cmake -Bbuild',
    # Cap at 4 jobs; Docker Desktop VMs OOM at higher parallelism.
    'JOBS=$(nproc)',
    'if [ "$JOBS" -gt 4 ]; then JOBS=4; fi',
    'cmake --build build -j"$JOBS"',
    'ldconfig',
])

# --no-deps preserves the pinned versions installed above.
Image += shell(commands=[
    'pip3 install --no-cache-dir --break-system-packages "setuptools>=61" wheel',
    'cd /src/aodt_gis && PYTHONPATH= pip3 install --no-cache-dir --break-system-packages --no-build-isolation --no-deps .',
])

Image += shell(commands=[
    'chown -R aerial:aerial /src/aodt_gis',
])

Image += raw(docker='ENTRYPOINT ["fixuid", "-q"]')
Image += raw(docker='CMD ["bash"]')
Image += workdir(directory='/src/aodt_gis')
Image += user(user='aerial')
