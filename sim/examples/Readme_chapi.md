# Fast Clickhouse Access

The shared library, chapi_bindings.<cpython-version>.so utilizes a fast Clickhouse C++ client to fetch CFRs from the database and utilizes pybind11 to wrap the CFRs into numpy arrays.  This shared object (located in /examples) is imported as a library in python. Then the CIRs/CFRs can be accessed via the 'read_cfrs_db' and 'read_cirs_db' api, e.g.:

	from chapi_bindings import read_cfrs_db
	from chapi_bindings import read_cirs_db

	cfrs=read_cfrs_db("localhost","dataBaseName",9000)
	cirs,delays=read_cirs_db("localhost","dataBaseName",9000)

The return values, cfrs/cirs/delays are hierarchical dictionary structures. The scripts section of the documentation explains the structure in detail.


Then the CIRs can be accessed via the 'read_cirs_db' api, e.g.:
	from chapi_bindings import read_cirs_db
	data,delays=read_cirs_db("localhost","dataBaseName",9000)

## Building from source
Follow the steps below to build the chapi_bindings.<cpython-version>.so from the source code:

## Start the AODT devel container
	>./container/run_aodt_sim_devel.sh
	>docker exec -it c_aodt_sim_$USER bash

## Build the bindings inside the devel container
	>cmake -Bbuild -GNinja -DCMAKE_BUILD_TYPE=RelWithDebInfo
	>cmake --build build -t chapi_bindings

The chapi_bindings.<cpython-version>.so will be in build/examples and needs to be added to the PYTHONPATH.

Example (Inside devel container):
	>PYTHONPATH=build/examples python3 examples/import_tables.py

For detailed usage of shared library, see extract_CFR.py.
