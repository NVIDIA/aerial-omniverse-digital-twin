#! /bin/bash -ex
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Each pytest invocation is isolated. Failures are recorded so later suites
# still run; the script exits non-zero after the summary if any suite failed.

cd "$(dirname "$(readlink -f "$0")")"

FAILED_SUITES=()

ALIGN_NOT_OSM='not TestOsmAlignment'
ALIGN_OSM='TestOsmAlignment'
SB_NOT_OSM='not TestOsm'
SB_OSM='TestOsm'

# Wall-clock budget of each suite, in seconds, keyed by its pytest arguments.
# A budget is the larger of three times the suite's median green time in this
# job and 1.5 times its slowest green run (gis:mr-tests history 2026-09-08 to
# 2026-10-08), rounded up to a minute and never below SUITE_BUDGET_FLOOR_S,
# which also applies to every suite not listed (the three GML suites marked
# below excepted). A suite over its budget is stopped (with the processes it
# started) and reported as failed by name with its time; the next suite then
# runs as usual. A budget of 0 means no limit.
SUITE_BUDGET_FLOOR_S=300
declare -A SUITE_BUDGET_S=(
    # Measured, not historical: these three carry this branch's repair, gate and slicing cost;
    # the two suites that run only with the network carry it too, at the merge pipeline's
    # time rather than a local one.
    ["test_user_paths.py"]=4800
    ["test_scenebuilder_e2e.py -k $SB_NOT_OSM"]=7200
    ["test_cesium3dtiles_alignment.py -k $ALIGN_NOT_OSM"]=900
    ["test_mixedsources.py"]=3600
    ["test_scenebuilder_e2e.py -k $SB_OSM"]=1200
    ["test_aodt_job_validation.py"]=420
    # Builds full GML scenes; sized with headroom for a slow or busy runner.
    ["test_georef_expected.py"]=900
    ["test_cesium3dtiles_alignment.py -k $ALIGN_OSM"]=480
)

run_suite() {
    local status=0
    local budget=${SUITE_BUDGET_S["$*"]:-$SUITE_BUDGET_FLOOR_S}
    local start=$SECONDS
    if [[ "$budget" -gt 0 ]]; then
        timeout --kill-after=30 "$budget" pytest "$@" || status=$?
    else
        pytest "$@" || status=$?
    fi
    local took=$((SECONDS - start))
    if [[ "$status" -ne 0 ]]; then
        if [[ "$budget" -gt 0 ]] && { [[ "$status" -eq 124 ]] || [[ "$status" -eq 137 ]]; } \
                && [[ "$took" -ge "$budget" ]]; then
            FAILED_SUITES+=("$* (over its ${budget} s budget: stopped after ${took} s)")
        elif [[ "$status" -eq 137 ]] || [[ "$status" -eq 9 ]]; then
            FAILED_SUITES+=("$* (killed — likely OOM)")
        else
            FAILED_SUITES+=("$*")
        fi
    fi
}

echo "Running end2end map tests......"
cd tests/

run_suite test_user_paths.py
run_suite test_quantizedmesh_exporter.py
run_suite test_osm3d_importer.py
run_suite test_aodt_job_validation.py
run_suite test_cli_aodt_usd.py
run_suite ../src/python/aodt_py/sim_ctrl_interface/tests/test_map_generator.py
run_suite test_s2_tiling.py
run_suite test_tiled_usd_visual_placement.py
run_suite test_tiled_usd_gml_textures_e2e.py
run_suite test_osm3d.py
run_suite test_osm_input.py
run_suite test_cesium3dtiles_georef.py
run_suite test_cut_mesh.py
run_suite test_mesh_coplanar.py
run_suite test_tessellation_mesh_ops.py
run_suite test_triangulation_multi.py
run_suite test_procedural_vegetation.py
run_suite test_mesh_join_loose.py
run_suite test_cesium3dtiles_b3dm.py
run_suite test_cesium3dtiles_alignment.py -k "$ALIGN_NOT_OSM"
run_suite test_cesium3dtiles_alignment.py -k "$ALIGN_OSM"
run_suite test_mixedsources.py
run_suite test_scenebuilder_e2e.py -k "$SB_NOT_OSM"
run_suite test_scenebuilder_e2e.py -k "$SB_OSM"
run_suite test_accuracy_gates.py -m "not elev"
run_suite test_georef_expected.py
run_suite test_local_frame_guard.py
run_suite test_crs.py
run_suite test_crs_helpers.py
run_suite test_exporter_units.py
run_suite test_footprints.py
run_suite test_ground_patches.py
run_suite test_georef_contract.py
run_suite test_gml_crs_detection.py
run_suite test_grounding_policy.py
run_suite test_instanced_veg_geodesy.py
run_suite test_layer_frames.py
run_suite test_mago_reprojection.py
run_suite test_terraform_single_source.py
run_suite test_terraform_terrain.py
run_suite test_terrain_sampler.py
run_suite test_terrarium_mercator.py
run_suite test_tiled_usd_vegetation.py
run_suite test_vertical_per_layer.py

if [[ "$1" = full ]]
then
    echo "Running additional tests..."
    # These suites have no run history in this job yet: no budget.
    SUITE_BUDGET_FLOOR_S=0
    run_suite test_accuracy_gates.py -m elev
    run_suite test_pipeline_consistency.py
    run_suite test_usd_metadata_writer.py
    run_suite test_georeferencing.py
    run_suite test_textures.py
    run_suite test_dem.py
    run_suite test_input_hash.py
    run_suite test_proj_grids.py
    run_suite test_normalizer_vertical.py
    run_suite test_osm3d_building_parts.py
    run_suite test_osm3d_cleanup.py
    run_suite test_cesium3dtiles_exporter.py
    run_suite test_cesium3dtiles_metadata.py
    run_suite test_aodt_usd_exporter_georeferencing.py
    run_suite test_building_part_compose.py
    run_suite test_chunking_comparison.py
    run_suite test_csv_vegetation.py
    run_suite test_dem_terrain_importer.py
    run_suite test_geotiff_terrain_resolution.py
    run_suite test_geotiff_terrain_sanitize.py
    run_suite test_srtm_geotiff_source.py
    run_suite test_terrain_validation.py
    run_suite test_normalizer_no_buildings.py
    run_suite test_osm3d_compose_parts.py
    run_suite test_osm3d_height_bins.py
    run_suite ../src/python/aodt_py/sim_ctrl_interface/tests/
fi

echo "==== suite summary ===="
if [[ ${#FAILED_SUITES[@]} -gt 0 ]]; then
    printf 'FAILED: %s\n' "${FAILED_SUITES[@]}"
    exit 1
fi
echo "All suites passed."
