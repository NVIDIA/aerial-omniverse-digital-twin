# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from platform import python_version_tuple, machine
from setuptools import setup, find_namespace_packages, Extension

# Check if BUILD_ID environment variable exists - from Jenkins
BUILD_ID = os.environ.get("BUILD_ID", "")
BUILD_TYPE = os.environ.get("BUILD_TYPE", "dev")
if BUILD_TYPE == "rel":
    BUILD_TYPE = ""  # don't use 'rel' in the build string

# The short X.Y version
VERSION = "1.3.0"
# Create release version according to PEP-0440
RELEASE = f"{VERSION}.{BUILD_TYPE}{BUILD_ID}"

# Get platform-specific tags
MACHINE = machine()
PYTHON_TAG = f'cp{python_version_tuple()[0]}{python_version_tuple()[1]}'

# Find all packages
packages = find_namespace_packages(
    where='.',
    exclude=['build*', 'dist*']
)

setup(
    name="aodt",
    version=RELEASE,
    description="NVIDIA Aerial Omniverse Digital Twin (AODT)",
    packages=packages,  # Use the discovered packages
    package_dir={'': '.'},
    package_data={
        'aodt': [
            'database/*.so*',
            'dt_server/*.so*',
            'emsolver/*.so*',
            'logger/*.so*',
            'mobility/*.so*',
            'utils/*.so*',
        ],
        'aodt.calibration': [
            '_calibration_emsolver*.so*',
        ],
    },
    include_package_data=True,
    python_requires=">=3.10,<3.13",
    zip_safe=False,  # due to C extensions
    ext_modules=[
        Extension(
            "aodt.dummy",  # Dummy extension to force platform-specific wheel
            sources=[],  # No actual sources needed
            optional=True  # Makes it not actually try to build
        )
    ]
)
