# Development Container

A pre-built Docker image that contains all build and test dependencies for the
Digital Twin client. It is the fastest way to get a working environment on any
platform that runs Docker.

## What is included

- CMake, gRPC, protobuf, UCX, clang-format
- Python 3 with pybind11, omegaconf, pytest, numpy
- The `aodt_client` Python package pre-built and installed
- `fixuid` so the container user matches your host UID/GID (avoids permission issues on bind-mounted files)

## Using the container

`client/container/run.sh` runs any command inside the CI image with the repository
mounted at its host path. Run it from the **repository root**.

Image resolution (first match wins): `IMAGE` if set -> your own local build
(`aodt-client-devel:$USER`, from `build.sh` with no args, if it exists) ->
the shared registry `:latest` tag. Set `IMAGE=some-other-tag` to force a
specific image.

```bash
# Open an interactive shell
./client/container/run.sh

# Build the client
./client/container/run.sh cmake -B client/build -DCMAKE_BUILD_TYPE=Release client/
./client/container/run.sh cmake --build client/build -j$(nproc)

# Run local tests
./client/container/run.sh bash -ex client/tests/mr_tests.sh
```

## Building the image

If a pre-built image is available for you (e.g. the shared registry
`:latest` tag), `run.sh` uses it automatically as a fallback. To build your
own local copy instead (e.g. after changing the `Dockerfile`), run:

```bash
./client/container/build.sh
```

This tags the image as `aodt-client-devel:$USER`, matching what `run.sh`
looks for automatically. Pass a custom tag as the first argument to
override:

```bash
./client/container/build.sh my-custom-tag
```
