#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate Python protobuf files from service.proto.

Run this before using the gRPC server.
"""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(".").resolve()
PROTO_FILE = Path("service.proto")
PB2_FILE = Path("service_pb2.py")
GRPC_FILE = Path("service_pb2_grpc.py")


def generate_protobuf_files() -> bool:
    """Generate Python protobuf and gRPC files from service.proto."""
    # Proto file lives alongside the generated stubs in dt_server/
    proto_file = PROTO_FILE

    if not proto_file.exists():
        print(f"❌ Proto file not found: {proto_file}")
        print("Run this script from src_py/aodt/dt_server/")
        return False

    # Generate in current directory but with proper package imports
    output_dir = BASE_DIR

    print(f"📁 Proto file: {proto_file}")
    print(f"📁 Output dir: {output_dir}")

    try:
        # Generate Python protobuf files
        cmd = [
            sys.executable,
            "-m",
            "grpc_tools.protoc",
            f"--proto_path={proto_file.parent}",
            f"--python_out={output_dir}",
            f"--grpc_python_out={output_dir}",
            str(proto_file),
        ]

        print(f"🔧 Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        # Check generated files
        generated_files = [
            PB2_FILE,
            GRPC_FILE,
        ]

        # After generation, fix the import in service_pb2_grpc.py
        grpc_file = GRPC_FILE
        if grpc_file.exists():
            with grpc_file.open("r", encoding="utf-8") as fh:
                content = fh.read()
            # Replace relative import with absolute import
            content = content.replace(
                "import service_pb2 as service__pb2",
                "from aodt.dt_server import service_pb2 as service__pb2",
            )
            with grpc_file.open("w", encoding="utf-8") as fh:
                fh.write(content)
            print("🔧 Fixed import in service_pb2_grpc.py")

        for file in generated_files:
            if file.exists():
                print(f"✅ Generated: {file}")
            else:
                print(f"❌ Missing: {file}")
                return False

        print("🎉 Protobuf generation successful!")
        return True

    except subprocess.CalledProcessError as e:
        print("❌ Failed to generate protobuf files:")
        print(f"Command: {' '.join(e.cmd)}")
        print(f"Error: {e.stderr}")
        return False
    except FileNotFoundError:
        print("❌ grpc_tools not found. Install with:")
        print("pip install grpcio-tools")
        return False


def install_requirements() -> None:
    """Install required packages."""
    packages = ["grpcio", "grpcio-tools", "protobuf"]

    for package in packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✅ {package} already installed")
        except ImportError:
            print(f"📦 Installing {package}...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", package], check=True
            )


if __name__ == "__main__":
    print("🚀 Setting up Digital Twin gRPC Server")
    print("=" * 50)

    # Install requirements
    install_requirements()

    # Generate protobuf files
    if generate_protobuf_files():
        print("\n✅ Setup complete!")
    else:
        print("\n❌ Setup failed")
        sys.exit(1)
