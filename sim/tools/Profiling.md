# Profiling

Several wrapper scripts over `aodt_sim` have been included to simplify obtaining profiles on different machines.

## Setup

In order to enable relevant compile-time flags to help with generating various profile reports please enable the `PROFILING_ENABLED`  cmake option.

```bash
cmake <common cmake options> -DPROFILING_ENABLED=ON ..
```

As we currently have a slew of cmake options, it's important to check in your `<build>/CMakeCache.txt` whether the option `NVTX_ENABLED` has been turned on. If not, it may be worth, deleting the `CMakeCache.txt` file and running configure and rebuilding again.

### Docker and host machine configuration
Sometimes performance counters may not be available without elevated priviledges and elevating settings on a host machine. One can follow the instructions [here](https://developer.nvidia.com/ERR_NVGPUCTRPERM).

## Obtaining Nsight systems profiles
To obtain a profile for any executable we can use the `nsys` cli interface.
```bash
nsys profile -o <output filename> <exec> <args>
```
This will start the application and profile from start to end.

Since `aodt_sim` runs as a service, and we may have ui interaction, a script `aodt_sim_nsys.sh` has been provided to only profile during handler play simulation start.

To obtain an overall system profile for a given scenario one can run.
```bash
cd <build_dir>
../tools/aodt_sim_nsys.sh "./aodt_sim" [aodt_args..]
# run a simulation
# Ctrl+C to to exit and generate the profiles

# It will say something like
# Generated:
#     <asim_root>/build/aodt_2024-05-14_18-53-28.nsys-rep
```

Currently each call to handler_sim (Start UE Mobility) will be captured. Other setup and adjustments will not be captured in the profile.

## Obtaining NCU kernel profiles (non-Optix)
To obtain a non-Optix kernel report one can run.
```bash
cd <build_dir>
ASIM_KERNEL=<kernel_name> ../tools/aodt_sim_kernel.sh <ncu options> "./aodt_sim" [aodt_args..]
# run a simulation
# Ctrl+C to to exit and generate the profiles

# It will say something like
# Generated:
#     <asim_root>/build/aodt_${ASIM_KERNEL}_2024-05-14_18-53-28.ncu-rep
```

Examples of relevant ncu options would be:
- `--launch-count=1`
- `--launch-skip=2`

## Obtaining NCU kernel profiles (Optix)
Optix kernels require the asim_emsolver backend to be recompiled with the `PROFILING_ENABLED` flag. You also need a newer version of ncu. [download](https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64/)
To obtain a non-Optix kernel report one can run.
```bash
cd <build_dir>
../tools/aodt_sim_optix.sh <ncu options> <aodt_sim_executable> [arguments...]
# run a simulation
# Ctrl+C to to exit and generate the profiles

# It will say something like
# Generated:
#     <asim_root>/build/aodt_optix_2024-05-14_18-53-28.ncu-rep
```

Examples of relevant ncu options would be:
- `--launch-count=1`
- `--launch-skip=2`

## Collecting Statistics
To collect statistics for top-level nvtx regions, first obtain a `<report.nsys>` nsight systems report file. Then the following script will summarize the total runtime for the given profile for each nvtx region.

```bash
# set environment variables
export PYTHONPATH=$(dirname $(realpath `which nsys`))/python/packages:$PYTHONPATH
export PYTHONPATH=$(dirname $(realpath `which nsys`))/python/packages/nsys_recipe/recipes:$PYTHONPATH
export PYTHONPATH=:/opt/nvidia/aodt_sim/tools:$PYTHONPATH

# usage: top_level_nvtx_summary.py [-h] --input INPUT [--regions REGIONS [REGIONS ...]]
python ../tools/top_level_nvtx_summary.py <report.nsys>
```

Sample output:
```bash
runEMSolver : 1661.234263 [ms]
asim_loop::schedule : 301.269931 [ms]
```