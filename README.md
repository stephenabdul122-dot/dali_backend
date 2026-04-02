# NVIDIA DALI Triton Backend

A Triton Inference Server backend that integrates NVIDIA DALI pipelines inside the Triton model execution flow.

This repository builds a shared Triton backend library for DALI, downloads the proper DALI wheel by default, and supports both GPU-enabled preprocessing and system-installed DALI packages.

## Features

- Triton backend for NVIDIA DALI preprocessing and data augmentation
- GPU support via CUDA
- Automatic or manual DALI wheel selection
- Configurable DALI backend parameters for Triton
- Unit tests using Catch2
- Sample benchmark and QA scenarios included

## Repository layout

- `src/` - backend implementation, DALI execution engine, and build targets
- `extern/Catch2/` - unit test framework
- `benchmarks/` - benchmark scenarios and Triton model repositories
- `docs/` - backend and model configuration documentation
- `qa/` - Triton QA tests and client examples
- `python/dali_backend/test_utils/` - Python client utilities for backend testing
- `DALI_VERSION` - default DALI version used during build

## Requirements

- CMake 3.18 or newer
- C/C++ compiler with C++17 support
- CUDA toolkit if GPU support is enabled
- Python 3.10 for the DALI wheel environment
- Network access to NVIDIA package index when downloading DALI
- Triton Inference Server compatible with backend API `r21.05`

## Build

From the repository root:

```bash
mkdir -p build
cd build
cmake .. \
  -DTRITON_ENABLE_GPU=ON \
  -DTRITON_DALI_SKIP_DOWNLOAD=OFF \
  -DDALI_VERSION=2.0.0 \
  -DCMAKE_INSTALL_PREFIX=/opt/triton
cmake --build . --target triton-dali-backend
```

### Build options

- `TRITON_ENABLE_GPU=ON|OFF` - enable or disable GPU support
- `TRITON_DALI_SKIP_DOWNLOAD=ON|OFF` - skip automatic DALI download and use a preinstalled DALI package
- `DDALI_VERSION=<version>` - explicit DALI wheel version
- `DALI_DOWNLOAD_PKG_NAME=nvidia-dali-cuda<major>0` - custom DALI package name
- `DALI_EXTRA_INDEX_URL` - alternate wheel index URL
- `DALI_DOWNLOAD_EXTRA_OPTIONS` - extra options for the DALI wheel installation command

If `TRITON_DALI_SKIP_DOWNLOAD=OFF`, the build reads `DALI_VERSION` from the repository file when `DDALI_VERSION` is not provided.

## Install

```bash
cmake --install . --prefix /opt/triton
```

The backend library is installed under:

```text
<install-prefix>/backends/dali
```

## Usage

Copy or link the installed backend into Triton Server's `backends/` directory, then start Triton with your model repository.

```bash
tritonserver --model-repository /models --backend-config=dali,release_after_unload=true
```

### Model configuration

Use Triton `config.pbtxt` files for DALI models. See `docs/config.md` for supported parameters and backend options, including:

- `num_threads`
- `split_along_outer_axis`
- `release_after_unload`

### Backend configuration

To free DALI memory on model unload, pass:

```bash
tritonserver --model-repository /models --backend-config=dali,release_after_unload=true
```

## Testing

Build the unit tests and run the generated binary:

```bash
cmake --build . --target unittests
./unittests
```

## Benchmarks and QA

- `benchmarks/` contains benchmarking examples and Triton performance analyzer scenarios
- `qa/` contains verification clients for model behavior and backend regressions

## Notes

- Triton backend API version is pinned to `r21.05`
- The build fetches Triton `common`, `core`, and `backend` repositories via `FetchContent`
- Default DALI version is `2.0.0`

## License

This project is licensed under the MIT License.
