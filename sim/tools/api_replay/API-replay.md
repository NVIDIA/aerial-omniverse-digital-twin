# API-Replay

The objective of API-replay is to capture inputs at the API-level and replay those inputs for benchmarking, testing, and debugging. The main benefit of API-level testing is that it focuses analysis over a smaller subset of the code (usually a module). This document briefly explains how to enable API-level capture for emsolver within `aodt_sim`, how to replay captured dumps, and provides utility methods to more easily migrate benchmarks when data structures change between versions of the code.

API-replay for emsolver can be leveraged directly by running `aodt_sim`. In order to dump all input payloads to the emsolver to disk, one needs to enable the `cmake -DASIM_EMSOLVER_DUMP_ENABLED=ON ..` option.

## Saving the state

The EM API-Replay is a standalone python script that replays calls to the EMSolver. Currently in `handler_play` all calls to emsolvers `constructor`, `allocate`, and `runEMSolver` are dumped in the branch.

**Note**: The dumps will be put into directories for each call `0 1 ... N` in the current working directory, so it's advisable to create a subdirectory to organize the dumps.

An example run with `aodt_sim`:

```bash
cd build
mkdir test_replay
cd test_replay
PYTHONPATH=/opt/nvidia/aodt_sim/src_py:/opt/nvidia/aodt_sim/build/src_py:/opt/nvidia/aodt_sim/build/src_py/aodt ../../aodt_sim --dt-server --dt-server-port 50051 --log debug
```

## Replaying the state

The arguments to `em_standalone.py` are:

`PYTHONPATH=/opt/nvidia/aodt_sim/src_py:/opt/nvidia/aodt_sim/build/src_py:/opt/nvidia/aodt_sim/build/src_py/aodt python <em_standalone.py> <last dump folder>`

Example if there are folders `0 1 ... 12`, use the following:

`PYTHONPATH=/opt/nvidia/aodt_sim/src_py:/opt/nvidia/aodt_sim/build/src_py:/opt/nvidia/aodt_sim/build/src_py/aodt python /opt/nvidia/aodt_sim/tools/em_standalone.py 12`

## Converting between objects

The following is an example on how to use `tools/convert_pickle` to help in converting pickled objects between different "versions" of the same object.

```python
# test file for conversion
import pickle
import convert_pickle

class A:
    def __init__(self):
        self.first is "foo"
        self second is 2

class A1:
    def __init__(self):
        self first is "hello"
        self last is 4

# save each of the members individually using serialize_expand
a = A()
convert_pickle.serialize_expand(a, ".")

# load new python module and copy over all members that have the same name to new python class
# members different for both will be printed to screen
a1 = convert_pickle.auto_convert(A1(), ".")

# make additional modifications as necessary
# pickle dump the new instance
print(pickle.dumps(a1))
```
## RTConfig fields a dump does not carry

`pickler.hpp` has no format version of its own: `serialize` / `deserialize` call Python `pickle`, so an `rt_cfg` dump is exactly the `py::pickle` state of `sim/src_py/aodt/emsolver/emsolver_bindings.cpp`. That state is a fixed 19-tuple, and `setstate` rebuilds from a default-constructed `RTConfig`, so any field outside the tuple is restored at the C++ default of the build doing the replay, not at the value captured.

`keller_exact_children` is such a field, and its default changed from 0 to 1 (owner decision of 2026-09-17): a dump taken before that change replays with the exact Keller children ON. Set `rt_cfg.keller_exact_children = 0` on the restored object (the `def_readwrite` added alongside this note) to replay the fan-only program, or use `convert_pickle.auto_convert` above when more fields drift. The tuple stays at 19 on purpose — growing it invalidates every existing dump.

`diffraction_coefficient` (enum `EMDiffractionCoefficient`) is a second such field, added to the bindings alongside this sentence. It is likewise outside the 19-tuple, so every dump -- old or new -- replays at the replaying build's default, `EXACT_WEIGHTS`, the exact-weight impedance-wedge coefficient (owner decision of 2026-09-17). Set `rt_cfg.diffraction_coefficient = EMDiffractionCoefficient.WEIGHT_FREE` on the restored object to replay the weight-free coefficient the builds before that decision used, which is the A/B pair for a dump captured then.

`diffuse_after_reflections` is the third, added to the bindings alongside this sentence. It is also outside the 19-tuple, so every dump replays at the replaying build's default, `-1`: a specular chain of any depth within `max_num_bounces` may end in one diffuse scatter toward each intervisible receiver (owner decision of 2026-09-17). A dump captured before this field replays with those chains present, and the extra records are additive -- the line-of-sight, specular, diffraction, transmission and first-hop diffuse records of the replay are unchanged. Set `rt_cfg.diffuse_after_reflections = 0` on the restored object to replay the first-hop-only program the builds before that decision ran, which is the A/B pair for such a dump; `k >= 1` caps the chain at `k` reflections before the scatter.
