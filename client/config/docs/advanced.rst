Advanced Features
=================

This page covers optional features beyond the core workflow described in
:doc:`quickstart`.

.. contents:: On this page
   :local:
   :depth: 2

Coordinate forms and projection
-------------------------------

Every length of a configuration is in meters, and so is every Cartesian
coordinate: ``x`` and ``y`` are meters from the map origin, and ``z`` is
the absolute height in meters in the map frame. ``lat`` and ``lon`` are
degrees, and ``alt`` is meters above the terrain. asim_em converts each
point to map units once, when it reads the configuration (Cartesian
values are divided by the map's ``meters_per_unit``; ``lat``/``lon`` go
through the map's projection), so map units never appear in a
configuration. The same holds for the RU positions, the UE waypoints and
the spawn zone.

============================================  ===  ===========================================================
Position factory                              dim  asim_em projection (z computation)
============================================  ===  ===========================================================
``Position.georef(lat, lon)``                 2    Project to map surface; z = terrain top **including** buildings
``Position.cartesian(x, y)``                  2    x, y in meters; project to map surface; z = terrain top **including** buildings
``Position.georef(lat, lon, alt)``            3    z = terrain_z + alt / meters_per_unit (alt in meters; terrain only, no buildings)
``Position.cartesian(x, y, z)``               3    x, y, z in meters; z is the absolute height, kept as given
============================================  ===  ===========================================================

For UE waypoint lists, every waypoint of the same UE must share the same
dim. The ``UE.add_waypoint`` API enforces this eagerly.
``SimConfig.add_spawn_zone`` accepts
only 2D points (asim_em hard-codes ``dim=2`` when projecting them).

At start-up asim_em logs one INFO line with the extents, in meters, of
the Cartesian RU positions, UE waypoints and spawn-zone points, next to
the map footprint (the box of the map tiles' ground planes) in meters,
and refuses a Cartesian point that lies outside the footprint with an
error that names the point, its value in meters and the footprint. A
configuration written in map units (the convention before Cartesian
coordinates became meters) is refused this way when its numbers fall off
the map; divide every Cartesian ``x``, ``y`` and ``z`` by
``1 / meters_per_unit`` (100 on a map in centimeters).

Start-up layout checks
~~~~~~~~~~~~~~~~~~~~~~

Every receiver carries a detector sphere of radius *r*
(``sim_em_sphere_radius``, meters). A layout that crowds these spheres
makes every ray cross several of them from its launch on, and the trace
costs more. Such a layout can be intended (a hall or a stadium with a few
square meters per UE, two small cells a few meters apart) and is simulated
as given, but a configuration whose numbers are in another unit produces
one too, so asim_em warns at start-up, with a message that says what
crowds the spheres and what would change it, when:

* a spawn zone gives each procedural UE less than one sphere footprint
  (``pi * r**2``) of area;
* RUs at more than one site all lie inside a box whose diagonal is
  shorter than ``4 * r`` (the sectors of one site, within ``r``, are one
  site);
* RUs lie inside UE receiver spheres at the first sample (every such RU
  is listed, the ones inside the most spheres first).

RU or UE positions outside the map footprint cannot be simulated and are
refused with an error. A calibration run reuses the layout of the
simulation it calibrates and is not checked again.

Urban Mobility
--------------

Enable urban mobility simulation with vehicles and procedural UEs:

.. code-block:: python

   config.enable_urban_mobility(vehicles=10)
   config.set_num_procedural_ues(50)
   config.set_perc_indoor_procedural_ues(0.0)  # 0-100
   config.set_ue_speed(min_speed=1.0, max_speed=5.0)

Define a spawn zone for procedural UEs as a counter-clockwise polygon:

.. code-block:: python

   config.add_spawn_zone([
       Position.georef(35.664, 139.746),
       Position.georef(35.663, 139.746),
       Position.georef(35.663, 139.747),
       Position.georef(35.664, 139.747),
   ])

GPX-Driven UEs
--------------

Create UEs whose mobility is driven by a GPX file instead of manually
defined waypoints:

.. code-block:: python

   # Create multiple UEs from a single GPX file
   config.add_ues_from_gpx(
       gpx_src="path/to/route.gpx",
       ue_ids=[10, 11, 12],
       use_pathfinding=True,   # default
   )

   # Customise individual UEs after creation
   ue10 = config.get_ue(10)
   ue10.set_radiated_power(20.0)

Vegetation
----------

Enable vegetation rendering from GeoJSON data:

.. code-block:: python

   # Auto-derive GeoJSON path from scene URL
   config.enable_vegetation()

   # Or provide an explicit path
   config.enable_vegetation("path/to/vegetation.geojson")

Explicit GeoJSON paths are used as-is. When vegetation is enabled, the
vegetation asset model path comes from the required ``vegetation_assets`` entry
in ``assets.yml`` and is emitted as
``gis.vegetation.vegetation_asset_path``.
The asset's ``rf_properties`` set the canopy's RF flags: with
``aerial_rf_transmission`` true (the default) a ray that crosses a canopy is
attenuated by the ITU-R P.833 vegetation law, and with it false the canopy
blocks every non-diffuse path that meets it.

``enable_vegetation`` writes ``gis.vegetation.active: true``. The flag
controls the pipeline's tree generation only: with it true, the trees of the
GeoJSON replace the trees the map carries under
``/World/vegetation/TreeInstancer``; with it false, no tree is generated and
none is removed. Trees already in the map are always read, so a map that
carries trees is simulated with them even when vegetation is not enabled.

Material Calibration
--------------------

Override default material properties with calibration files, and choose
which surfaces use which material with assignment files:

.. code-block:: python

   from _config import GeoTargets

   # Building materials
   config.add_material_definition("path/to/definitions.json", GeoTargets.BLDG)
   config.add_material_assignment("path/to/assignments.json", GeoTargets.BLDG)

   # Vegetation materials
   config.add_material_definition("path/to/veg_defs.json", GeoTargets.VEG)
   config.add_material_assignment("path/to/veg_assigns.json", GeoTargets.VEG)

Definition files are read after the section's ``default`` file, in the order
added. A material name that an earlier file already defines is replaced by the
later definition, which keeps the earlier material id: a definition file can
change a standard material such as ``concrete`` by naming it.

.. _material-assignment-files:

Material assignment files
~~~~~~~~~~~~~~~~~~~~~~~~~

On a map whose meshes carry ``primvars:GlobalSurfaceHash``, the material of
each triangle comes from the assignment files, not from the map. An
assignment file is a JSON object that maps a hash to a material name:

.. code-block:: json

   {
     "1111111111111111111": "brick",
     "2222222222222222222": "glass",
     "3333333333333333333": "metal"
   }

``examples/material_assignment_example.json`` holds this template; replace the
placeholder hashes with the hashes of your map. The name may be any material
of the section's ``default`` file, such as the standard names ``concrete``,
``brick``, ``plasterboard``, ``glass``, ``metal`` or ``medium_dry_ground``, or
any material of an added definition file. An unknown name fails the run. For
vegetation, the keys are the ``vegetation:MaterialHash`` values of the
vegetation instances and the names come from ``sim.VegetationMaterials``.

The file is yours to write; it is not only a calibration output. The viewer's
"Material Assignment" button exports it for the buildings you assign a
material to. A calibration run writes the same format, with its own material
names, in ``association.json``.

The ``assignment`` key is a list, applied in order: for a hash present in
several files, the later file wins. Each ``add_material_assignment`` call
appends one file, and a calibration run appends its own file last, so a
calibrated assignment takes precedence over the files before it. In YAML:

.. code-block:: yaml

   sim:
     Materials:
       default: test_data/assets/materials.json
       calibration:
         assignment:
         - path/to/my_assignment.json      # applied first
         - path/to/viewer_assignment.json  # wins for a hash in both files

A triangle whose hash is in no file uses the first material of the
``default`` file, ``concrete`` in the standard set. Each run logs one line
about it: a WARNING that names the fallback material and counts the
triangles without an entry for buildings, interiors and terrain, or an INFO
line when every triangle is assigned. Vegetation instances get a line of their
own. On maps from the map pipeline, every interior slab carries the one
reserved key ``18446708889337462785`` (``0xFFFFE00000000001``, the class tile
whose 19 high bits are all set), so an entry for that key sets the material
of every slab at once; terrain triangles keep hash ``0``. Maps exported
before this change carry hash ``0`` on interiors and terrain alike, where
an entry for ``"0"`` applies to both.
Meshes without ``primvars:GlobalSurfaceHash`` keep the material of their
``primvars:MaterialTag`` and are not counted.

Diffuse footprint in the calibration recompute
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Material fitting re-evaluates the amplitude of every exported ray path from
its points. It therefore prices a far diffuse patch the way the solver did:
by the area one launch ray's tube intercepts. Write ``dS`` for the surface
element area of the mesh, ``L`` for the unfolded length from the launch
point to the patch, ``N`` for the launched ray count and ``cos`` for the
cosine of the launch-side leg at the patch. The effective area is then

.. code-block:: text

   A_eff = max(dS, 4 * pi * L^2 / (N * cos))

Two rules share that expression and differ in where the ray that found the
path was launched from:

- Transmitter side (every ordinary diffuse path): ``L`` is the unfolded
  length from the transmitter to the patch, ``N`` is the launched ray count
  derived from ``emitted_rays_in_thousands`` and ``cos`` is the incident
  leg's cosine at the patch.
- Receiver side (scatter-first chains, typed emission, diffuse, one or more
  reflections, reception): the solver builds these from the receiver with a
  fixed fan of 10 242 directions, so ``L`` is the unfolded length from the
  receiver through the reflection points to the patch, ``N`` is the fan's
  ray count and ``cos`` is the receiver-side leg's cosine at the patch.

The recompute selects the rule from the exported interaction sequence; the
simulation itself is not affected, its taps already carry the solver's
pricing.

Calibration Runs
----------------

Calibration runs start from a simulation YAML that has already been generated
and run. Reload that same YAML with :py:meth:`SimConfig.from_yaml_file`, add the
top-level calibration settings, then load the calibration YAML through the
Digital Twin client and call ``client.run_calibration()``.

.. code-block:: python

   from _config import SimConfig

   config = SimConfig.from_yaml_file("example_generated_YAML_config.yml")

   config.set_calibration_targets(
       materials=False,
       veg_materials=False,
       rus=False,
       rus_beams=False,
       ues=True,
   )
   config.add_calibration_measurement(
       ru_id=1,
       ue_id=1,
       measurement_file="path/to/measurements/ru1_ue1.csv",
   )
   config.set_calibration_timeline(start=0, step=1, end=640)
   config.set_calibration_output("test_calibration_run/output")

At export time, calibration YAML requires at least one measurement and a
non-empty output folder key.

Runnable examples:

- ``client/examples/example_calibration.py`` runs the base simulation, reloads
  the scenario with calibration settings, and starts calibration.
- ``client/examples/example_client_calibration_yaml_config.py`` shows how to
  generate both the base simulation YAML and the calibration YAML.

Building RF Attributes
----------------------

Control RF interaction properties for building exteriors and interiors.
Attributes are emitted under the ``sim.BldgExterior`` and
``sim.BldgInterior`` YAML sections.

.. code-block:: python

   # Exterior buildings: all RF features enabled
   config.set_bldg_exterior_attr(
       activate_rf=True,
       activate_diffraction=True,
       activate_diffusion=True,
       activate_transmission=True,
       diffuse_surface_element_area=1.0,
       building_ids=[],          # empty = all buildings
   )

   # Interior buildings: no diffusion
   config.set_bldg_interior_attr(
       activate_rf=True,
       activate_diffraction=True,
       activate_transmission=True,
       building_ids=["bldg_01", "bldg_02"],  # specific buildings
   )

Diffusion (``activate_diffusion``, emitted as ``AerialRFDiffuse``) also
decides how a mesh's reflected power is shared. With diffusion off on a mesh,
as on the interior buildings above, its specular reflections and wedge faces
carry the whole reflected power; with diffusion on, the roughness law of the
material (its scattering coefficient, or its RMS roughness) splits it between
the specular and the diffuse part.

Custom Antenna Patterns
-----------------------

Panels can be created from built-in pattern constants, string names, or
files:

.. code-block:: python

   # Built-in pattern names
   panel = Panel.create_panel([Panel.THREE_GPP_38901], 3600)

   # Customized pattern files (CSV or FFD)
   panel = Panel.create_panel([Panel.THREE_GPP_38901, "/path/to/custom_pattern.csv"], 3600)

   # File-based panel (entire config from file)
   panel = Panel.create_panel_from_file("path/to/custom_panel.csv")

Additional panels beyond the defaults can be added and assigned to
specific RUs or UEs:

.. code-block:: python

   extra_panel = Panel.create_panel([AntennaElement.Isotropic], 3600)
   config.add_panel(extra_panel)

   ru = Nodes.create_ru(ru_id=2, frequency_mhz=3600)
   ru.assign_panel(extra_panel)
   config.add_ru(ru)

.. TODO: Don't exposed to users in 1.5
.. Bounding Box Window
.. -------------------

.. Set a bounding box window for the GIS section:

.. .. code-block:: python

..    config.set_bbox_window([
..        Position.georef(35.660, 139.744),
..        Position.georef(35.665, 139.749),
..    ])

Ray Tracing Model
-----------------

Configure the EM ray tracing solver:

.. code-block:: python

   from _config import DiffusionModel, TruncationScope

   config.set_ray_tracing_model(
       diffuse_type=DiffusionModel.DIRECTIONAL,
       interactions=5,
       max_num_paths_per_ant_pair=1000,
       emitted_rays_in_thousands=500,
       fast_mode=True,
       max_num_transmissions=10,
       rx_sphere_radius_m=2.0,
   )
   config.set_em_solver_footprint(
       truncation_scope=TruncationScope.COMMON_SET,
       vram_budget_bytes=0,
   )
   config.set_ray_tracing_diagnostics(write_truncation_receipts=True)

Fast mode is the default. The solver traces the receiver centres and
derives the per-antenna-pair records from those centre paths; the
``raypaths`` table then holds one centroid ray per path per RU-UE pair.
``fast_mode=False`` selects slow mode, which traces every antenna pair
at every symbol; a configuration file selects it with
``sim_em_fast_mode: false`` under the Scenario attributes.

``rx_sphere_radius_m`` is always emitted as ``sim_em_sphere_radius``.
The default ``2.0`` overrides a different asset-authored radius even
when the caller does not pass the new argument.

CIR angle buffers are not authored in Start YAML. Pass the required
``write_cir_angles`` argument to ``allocate_cirs_memory`` instead; the
simulation itself never reads them and runs with them off. The
latest client and server must be deployed together. When
``write_cir_angles=False``, ``allocation.validate_angles_allocation`` is false,
individual angle accessors raise, and ``to_numpy_all_cir`` still
returns the ``angles_of_departure`` and ``angles_of_arrival`` keys as
empty dictionaries.

.. TODO: Not matured yet, may change in future releases
.. Bulk Attribute Updates
.. ----------------------

.. Set attributes on multiple elements at once.  An empty ``ids`` list
.. acts as a wildcard (all elements of that type).

.. .. code-block:: python

..    # Set height for all UEs
..    config.set_ues_height(height_m=1.5)

..    # Set power for specific UEs
..    config.set_ues_power(radiated_power_dbm=23.0, ids=[1, 2])

..    # Set power for all RUs
..    config.set_rus_power(radiated_power_dbm=40.0)

.. For full control, use the generic ``set_attributes`` API:

.. .. code-block:: python

..    config.set_attributes(
..        prim_type="RUs",
..        ids=[1, 2],
..        attributes={"aerial_gnb_radiated_power": 40.0},
..    )

..    # String-keyed sections (Materials, VegetationMaterials)
..    config.set_attributes(
..        prim_type="Materials",
..        ids=["concrete", "glass"],
..        attributes={"some_property": 0.5},
..    )

Post-Add Mutation
-----------------

After adding elements to the config, you can retrieve and modify them:

.. code-block:: python

   # Retrieve mutable references
   ue = config.get_ue(1)
   ru = config.get_ru(1)
   panel = config.get_panel(2)

   # Modify
   ue.set_radiated_power(20.0)
   ue.clear_waypoints()
   ue.add_waypoint(Position.georef(35.664, 139.747))
   ru.set_fft_size(2048)
   ru.set_subcarrier_spacing(15.0)

   # Remove a UE entirely
   config.remove_ue(1)

   # Clear waypoints via SimConfig
   config.clear_waypoints(ue_id=2)

Importing an Existing YAML Config
---------------------------------

The build-from-scratch flow in :doc:`quickstart` is the primary entry
point for new configs. To re-edit a previously generated AODT YAML
without rebuilding it field by field, use
:py:meth:`SimConfig.from_yaml_file` and then mutate the returned
:class:`SimConfig` with the normal builder API.

Caveats:

- The import is **semantic, not byte-preserving**: comments, scalar
  style, anchors, duplicate keys, and original ordering are not
  preserved on round-trip.
- The import path assumes the YAML file was generated by this client
  library. Foreign YAMLs are not guaranteed to be supported.
- Asset defaults are read from the YAML's ``sim.*.default`` keys, so
  no ``assets.yml`` path is required.

The following snippet mirrors
``examples/example_import_yaml_config.py``: load a YAML, edit a few
global settings, swap the antenna pattern on the default RU/UE panels,
and bulk-update radiated power across every node:

.. code-block:: python

   from _config import (
       SimConfig, AntennaElement, DiffusionModel,
   )
   from omegaconf import OmegaConf

   config = SimConfig.from_yaml_file("example_generated_YAML_config.yml")

   # Global edits
   config.set_simulation_id("test_new_sim_id")
   config.set_timeline(duration=5, interval=1)
   config.set_num_batches(2)
   config.set_ray_tracing_model(DiffusionModel.LAMBERTIAN, 5, 500, 500)

   # Switch the default RU/UE panels to new antenna elements.
   # get_default_ru_panel_id() returns the id of the panel registered
   # as sim_gnb_panel_type in the YAML.
   ru_panel_id = config.get_default_ru_panel_id()
   config.get_panel(ru_panel_id).set_antenna_elements(
       [AntennaElement.Isotropic]
   )

   ue_panel_id = config.get_default_ue_panel_id()
   config.get_panel(ue_panel_id).set_antenna_elements(
       [AntennaElement.InfinitesimalDipole]
   )

   # Bulk-update radiated power across every RU and UE.
   for ru_id in config.get_ru_ids():
       config.get_ru(ru_id).set_radiated_power(43.0)
   for ue_id in config.get_ue_ids():
       config.get_ue(ue_id).set_radiated_power(23.0)

   OmegaConf.save(config.to_dict(), "example_new_YAML_config.yml")

To target a specific node instead of the global default panel, look up
the panel ID through the node:

.. code-block:: python

   ru = config.get_ru(1)
   config.get_panel(ru.panel_id()).set_antenna_elements(
       [AntennaElement.Isotropic]
   )

A runnable version of this flow lives at
``client/examples/example_import_yaml_config.py``.

Wideband Simulation
-------------------

Enable wideband channel simulation (automatically enabled when adding
``DBTable.CFRS``):

.. code-block:: python

   config.enable_wideband()
