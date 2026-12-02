# Aerial GIS

Converts geospatial data (CityGML, OpenStreetMap, or existing USD scenes) into AODT-compliant USD stages. The pipeline generates terrain, building interiors, mobility domains, per-face `GlobalSurfaceHash` primvars, and can export to Cesium 3D Tiles or quantized-mesh terrain.

![Manhattan skyline](images/nyc_with_ground.png)

## Overview

The pipeline is a Python package (`aodt_py`) with C++ extensions for mesh conversion (CityGML, OSM, geometry). Most workflows use `aodt-job`. The `aodt_gis` binary can convert CityGML to USD directly.

### Supported job types

| Job | Source data | Key flags |
|-----|------------|-----------|
| `osm` | OpenStreetMap (bounding box) | `--coords minLon minLat maxLon maxLat` |
| `gml` | CityGML files | `--input_files *.gml` (`--epsg_in` optional; CRS is read from `srsName`) |
| `usd` | Existing USD scene | `--files input.usd` |

### Export formats

Every job produces a monolithic USD file. Additionally, the pipeline supports:

- **Cesium 3D Tiles** (`--export cesium3dtiles --cesium3dtiles_output DIR`) — GLB/B3DM tiles with Draco compression and optional gzip
- **Quantized-mesh terrain** (`--export quantizedmesh --quantizedmesh_output DIR`) — Cesium-compatible terrain tiles written directly from the USD scene mesh (no GeoTIFF intermediary)
- **Tiled USD** (`--export tiled-usd --tiledusd_output DIR`) — split into spatial tiles for large scenes

B3DM tiles store each building's `GlobalSurfaceHash` keys in the batch table as one
comma-joined string of decimal digits (for example `"18446708889337462785,7"`). The
keys are 64-bit integers, and a browser reads a JSON number as a double, so a key
above 2^53 written as a number arrives rounded and no longer matches its material
assignment. B3DM tilesets exported before this format change still hold the keys as
numbers; regenerate them to get exact material-assignment keys. GLB tiles store the
keys as a binary UINT64 property and are not affected.

## Build

The supported way to build and run this project is the `aodt-gis`
image. Build from the committed `Dockerfile` in this directory.

**Prerequisites:** [Docker](https://docs.docker.com/get-docker/). The
`Dockerfile` starts `FROM nvcr.io/nvidia/base/ubuntu:noble-20260810`
(NVIDIA's public Ubuntu base image).
Run `docker login nvcr.io` so that base image can be pulled.

### Run the committed Dockerfile

From this directory (`gis/` in the monorepo), build then smoke-test the baked image (no bind mount):

**Linux / macOS**

```bash
docker build -t aodt-gis:$USER .
docker run --rm aodt-gis:$USER aodt-job --help
```

**Windows (PowerShell)**

```powershell
docker build -t aodt-gis:$env:USERNAME .
docker run --rm aodt-gis:$env:USERNAME aodt-job --help
```

`$USER` and `/tmp` are bash-only; use `$env:USERNAME` on PowerShell.

### Interactive shell (host repo mounted)

Linux / macOS (or Git Bash):

```bash
IMAGE=aodt-gis:$USER ./container/run.sh
```

Windows (PowerShell):

```powershell
docker run --rm -it -v ${PWD}:/src/aodt_gis -w /src/aodt_gis aodt-gis:$env:USERNAME
```

The mount overlays the copy baked into the image. Rebuild and test inside:

```bash
cmake -Bbuild && cmake --build build -j && ./mr_tests.sh
```

`./container/run.sh` is bash-only. `./container/build.sh` is the same as
`docker build` and tags `aodt-gis:$USER`.

<details>
<summary>Build from Source (locally)</summary>

### Build natively (without Docker)

```bash
cmake -Bbuild
cmake --build build -j
./build/aodt_gis -h
```
</details>

### Python package

The Python pipeline is installed as part of the container build. To install it
manually, from this directory (`gis/` in the monorepo, or `/src/aodt_gis`
inside the container):

```bash
pip install .
```

This registers four CLI entry points: `aodt-job` (unified OSM/GML/USD pipeline),
`aodt-usd-job` (USD job via the job system), `aodt-usd` (USD files through
SceneBuilder without a job YAML), and `aodt-gis-worker` (Temporal worker).

## Usage

### `aodt-job` (unified CLI)

The `aodt-job` command accepts either a YAML string or flag-based arguments:

```bash
aodt-job --job <osm|gml|usd> --output /path/to/output.usd [job-specific flags] [shared flags]
```

Alternatively, pass a YAML string as a single argument:

```bash
aodt-job '{job: osm, output: /tmp/out.usd, coords: [-74.01, 40.70, -74.00, 40.72]}'
```

### Shared flags (all job types)

| Flag | Default | Description |
|------|---------|-------------|
| `--disable_interiors` | `false` | Skip interior floor slicing |
| `--terrain_clip_margin` | `100.0` | Terrain clipping margin (meters) |
| `--export` | `usd` | Export formats: `usd`, `cesium3dtiles`, `quantizedmesh`, `tiled-usd` |
| `--include_elevation` | `false` | Fetch/use elevation data for terrain |
| `--ground_source` | (auto) | Override the terrain source: `terrarium`, `srtm`, `geotiff` (with `--terrain_geotiff_path`), or `gml` (the input GML's TINRelief only). Combining it with `--include_elevation false` is rejected. OSM jobs only consult it when `--include_elevation true`, and default to `terrarium` (AWS Terrarium DEM tiles, EGM96 orthometric, converted to WGS-84 ellipsoidal). GML jobs import the requested DEM in place of the input GML's TINRelief, also when `--include_elevation` is omitted; without `--ground_source` they use the TINRelief, with Terrarium as a fallback when `--include_elevation true` and no DEM data is present. |

Run `aodt-job --help` for the full list of harmonization, mobility, and export parameters.

### Georeferencing

Every georeferenced output USD carries `asim:crs` (always a projected,
datum-preserving CRS — e.g. `EPSG:6691`, the JGD2011 UTM zone 54 CRS, for
JGD2011 input rather than WGS-84 UTM), `asim:center_lat`/`asim:center_lon`
(the scene anchor), and `asim:vertical_datum` (omitted when no terrain was
imported — buildings grounded onto the generated flat placeholder are not
ellipsoidal heights).

- `--ground_buildings auto|always|never` — snap building bases to terrain.
  `auto` (default) and `always` ground every building onto the terrain (or
  the flat placeholder when none was imported); `never` keeps the source's
  absolute heights. A WARNING is logged when the source bases and the DEM
  disagree by more than 3 m (median) — typical for SRTM-derived Terrarium
  tiles in dense cities, where the DEM is biased upward by rooftops.
- `--vertical_datum` is a fill-in for layers that don't declare one; layers
  keep their own declared datum.
- Missing geoid grids are a hard error: install the PROJ grids (the image
  bundles the common ones) or enable `PROJ_NETWORK`. Ballpark (datum-less)
  transformations are likewise a hard error.

## Examples

Commands assume you are in this directory (`gis/` in the monorepo, or
`/src/aodt_gis` inside the container). Sample downloads and job outputs go
under `$AODT_GIS_DATA`. Inside the image that defaults to `/src/aodt_gis/data`;
from a checkout it defaults to `data/` next to this README when the Python
package can see the GIS tree. Set it explicitly if needed:

```bash
export AODT_GIS_DATA="${AODT_GIS_DATA:-$PWD/data}"
```

### Download sample data

Tokyo sample data comes from [PLATEAU](https://www1.mlit.go.jp/en/toshi/daisei/plateau_en_2.html), Helsinki from [Karttaparvelu](https://kartta.hel.fi/3d/), and Zurich from the [Zurich 3D city model](https://www.stadt-zuerich.ch/geodaten/). For a broader list of publicly available CityGML data, see the [Awesome CityGML Github](https://github.com/OloOcki/awesome-citygml).

Download source data using the scripts in `samples/`:

```bash
cd samples
./get_tokyo.bash
./get_kyoto.bash
./get_zurich.bash
```

### Batch generation

Generate all sample maps at once:

```bash
cd examples
python3 generate_samples.py -i <src_folder> -o <dest_folder>
```

Omit `-i` and `-o` to use `$AODT_GIS_DATA`.

### OSM examples

<details>
<summary><strong>New York — flat (no elevation)</strong></summary>

```bash
aodt-job --job osm \
  --output "$AODT_GIS_DATA/nyc.usd" \
  --coords -74.01953 40.70016 -74.0037 40.72407
```
</details>

<details>
<summary><strong>New York — with Terrarium DEM</strong></summary>

`--include_elevation true` defaults to fetching AWS Terrarium DEM tiles
(EGM96 orthometric → WGS-84 ellipsoidal). Heights in the resulting USD,
Cesium 3D Tiles, and quantized-mesh outputs are absolute ellipsoidal.

```bash
aodt-job --job osm \
  --output "$AODT_GIS_DATA/nyc_with_terrain.usd" \
  --coords -74.01953 40.70016 -74.0037 40.72407 \
  --include_elevation true
```
</details>

<details>
<summary><strong>New York — with terrain + Cesium 3D Tiles export</strong></summary>

```bash
aodt-job --job osm \
  --output "$AODT_GIS_DATA/nyc.usd" \
  --coords -74.01953 40.70016 -74.0037 40.72407 \
  --include_elevation true \
  --export usd cesium3dtiles \
  --cesium3dtiles_output "$AODT_GIS_DATA/nyc_tiles"
```
</details>

<details>
<summary><strong>New York — with quantized-mesh terrain export</strong></summary>

```bash
aodt-job --job osm \
  --output "$AODT_GIS_DATA/nyc.usd" \
  --coords -74.01953 40.70016 -74.0037 40.72407 \
  --include_elevation true \
  --export usd quantizedmesh \
  --quantizedmesh_output "$AODT_GIS_DATA/nyc_qm"
```
</details>

### GML examples

<details>
<summary><strong>Tokyo — with DEM elevation from GML files</strong></summary>

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/tokyo.usd" \
  --input_files \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/dem/533936_dem_6697_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/dem/533935_dem_6697_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393599_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393690_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393589_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393680_bldg_6697_2_op.gml" \
  --epsg_out 32654
```
</details>

<details>
<summary><strong>Tokyo — with Terrarium DEM fallback</strong></summary>

When GML files don't include DEM data, `--include_elevation true` falls
back to fetching AWS Terrarium DEM tiles (EGM96 orthometric → WGS-84
ellipsoidal). Building Z values from the JGD2011 compound CRS (EPSG:6697)
are converted independently via PROJ.

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/tokyo_with_terrarium.usd" \
  --input_files \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393599_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393690_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393589_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393680_bldg_6697_2_op.gml" \
  --epsg_out 32654 \
  --include_elevation true
```
</details>

<details>
<summary><strong>Tokyo — flat (no elevation)</strong></summary>

`--epsg_in` is optional: the CRS is read from each file's `srsName`. It is
shown here as an explicit override — pass it when `srsName` is absent or
declares the wrong CRS.

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/tokyo_flat.usd" \
  --input_files \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393599_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393690_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393589_bldg_6697_2_op.gml" \
    "$AODT_GIS_DATA/13100_tokyo23-ku_2022_citygml_1_2_op/udx/bldg/53393680_bldg_6697_2_op.gml" \
  --epsg_in 6697 --epsg_out 32654
```
</details>

<details>
<summary><strong>Kyoto — with DEM elevation from GML files</strong></summary>

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/kyoto.usd" \
  --input_files \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/dem/523546_dem_6697_00_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354610_bldg_6697_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354611_bldg_6697_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354600_bldg_6697_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354601_bldg_6697_op.gml" \
  --epsg_out 32654
```
</details>

<details>
<summary><strong>Kyoto — flat (no elevation)</strong></summary>

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/kyoto_flat.usd" \
  --input_files \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354610_bldg_6697_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354611_bldg_6697_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354600_bldg_6697_op.gml" \
    "$AODT_GIS_DATA/26100_kyoto-shi_2022_citygml_1_op/udx/bldg/52354601_bldg_6697_op.gml" \
  --epsg_out 32654
```
</details>

<details>
<summary><strong>Zurich — flat (projected CRS, no EPSG codes needed)</strong></summary>

Because the source data is in a projected coordinate system with units of metres, EPSG codes are not required:

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/zurich.usd" \
  --input_files "$AODT_GIS_DATA/Zurich_LoD2_CityGML"/*.gml
```
</details>

<details>
<summary><strong>Helsinki — with Cesium 3D Tiles export</strong></summary>

```bash
aodt-job --job gml \
  --output "$AODT_GIS_DATA/helsinki.usd" \
  --input_files "$AODT_GIS_DATA/helsinki_sample.gml" \
  --epsg_out 32635 \
  --include_elevation true \
  --export usd cesium3dtiles \
  --cesium3dtiles_output "$AODT_GIS_DATA/helsinki_tiles"
```
</details>

### USD examples

The `usd` job reprocesses an existing USD scene through the AODT pipeline, adding interiors, mobility domains, `GlobalSurfaceHash` primvars, and a ground plane if missing. Georeferencing is read from the USD metadata (`asim:crs`, `asim:center_lat`, `asim:center_lon`) or supplied via CLI overrides.

<details>
<summary><strong>Reprocess an existing USD</strong></summary>

```bash
aodt-job --job usd \
  --output "$AODT_GIS_DATA/scene_aodt.usd" \
  --files "$AODT_GIS_DATA/scene.usd"
```
</details>

<details>
<summary><strong>Reprocess with manual georeferencing</strong></summary>

If the input USD lacks `asim:*` metadata, supply CRS and anchor coordinates manually:

```bash
aodt-job --job usd \
  --output "$AODT_GIS_DATA/scene_aodt.usd" \
  --files "$AODT_GIS_DATA/scene.usd" \
  --crs EPSG:32654 --lat 35.6812 --lon 139.7671
```
</details>

<details>
<summary><strong>USD without terrain</strong></summary>

If the input contains only buildings (no terrain mesh), disable terrain import:

```bash
aodt-job --job usd \
  --output "$AODT_GIS_DATA/buildings_aodt.usd" \
  --files "$AODT_GIS_DATA/buildings_only.usd" \
  --terrain_included false
```
</details>

### C++ converter

`./build/aodt_gis` converts CityGML files to a USD stage without the Python job pipeline:

```bash
./build/aodt_gis -h

Usage: ./aodt_gis INPUT_FILES STAGE_URL [-h] [-v] [-u] [-i] [-e] [-s SCALING] [-t X,Y,Z] [-l] [--texdir] [--texture_prefix] [--textures]
```

See `./build/aodt_gis -h` for full flag details.

