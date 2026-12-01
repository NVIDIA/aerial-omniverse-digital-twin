API Reference
=============

This page documents the public classes and enums in the ``_config`` module
(C++ with pybind11 bindings).

.. contents:: On this page
   :local:
   :depth: 3

Enums
-----

SimMode
~~~~~~~

.. py:class:: SimMode

   Simulation mode.

   .. py:attribute:: EM

      Electromagnetic simulation mode.

DBTable
~~~~~~~

.. py:class:: DBTable

   Result tables that can be persisted to the database.

   .. py:attribute:: CIRS

      Channel Impulse Response.

   .. py:attribute:: CFRS

      Channel Frequency Response. Adding this table automatically
      enables wideband simulation.

   .. py:attribute:: RAYPATHS

      Ray path data.

GeoTargets
~~~~~~~~~~

.. py:class:: GeoTargets

   Target geometry type for material calibration operations.

   .. py:attribute:: BLDG

      Building materials (``sim.Materials`` section).

   .. py:attribute:: VEG

      Vegetation materials (``sim.VegetationMaterials`` section).

DiffusionModel
~~~~~~~~~~~~~~

.. py:class:: DiffusionModel

   EM diffusion model for ray tracing.

   .. py:attribute:: LAMBERTIAN

      Lambertian diffusion.

   .. py:attribute:: DIRECTIONAL

      Directional diffusion.

TruncationScope
~~~~~~~~~~~~~~~

.. py:class:: TruncationScope

   Path-truncation scope used when retaining CIR paths. Python names
   match ``EMTruncationScope`` in the EM solver bindings.

   .. py:attribute:: POOLED

      Pooled truncation across element pairs (0).

   .. py:attribute:: COMMON_SET

      Common path set across element pairs (1). This is the default.

Data Classes
------------

Position
~~~~~~~~

.. py:class:: Position

   A geographic or Cartesian position.

   .. py:staticmethod:: georef(lat: float, lon: float, alt: Optional[float] = None) -> Position

      Create a georeferenced position from latitude and longitude in
      degrees. *alt* is an altitude offset above terrain in meters. When
      *alt* is set, the point is 3D and AODT projects ``z = terrain_z + alt``.
      When *alt* is ``None``, the point is 2D and AODT
      projects ``z`` to the terrain+buildings surface.

   .. py:staticmethod:: cartesian(x: float, y: float, z: Optional[float] = None) -> Position

      Create a Cartesian position in meters: *x* and *y* are meters from
      the map origin, *z* is the absolute height in meters in the map
      frame (not a height above the terrain; use ``georef`` with *alt*
      for that). When *z* is ``None``, the point is 2D and AODT
      projects ``z`` to the terrain+buildings surface. AODT divides
      *x*, *y* and *z* by the map's ``meters_per_unit`` when it reads the
      configuration and refuses, at start-up, a point that lies outside
      the map; a configuration written in map units needs its Cartesian
      values divided by ``1 / meters_per_unit`` (100 on a map in
      centimeters).

Waypoint
~~~~~~~~

.. py:class:: Waypoint

   UE waypoint with position and mobility parameters.

   .. py:attribute:: position
      :type: Position

   .. py:attribute:: speed
      :type: float

      Speed in m/s.

   .. py:attribute:: pauseDuration
      :type: float

      Pause duration in seconds.

   .. py:attribute:: azimuthOffset
      :type: float

      Azimuth offset in degrees.

S3Config
~~~~~~~~

.. py:class:: S3Config(bucket="", provider="", endpoint_url="", access_key="", secret_key="", region="us-east-1")

   Reusable S3 connection credentials. Used by
   :py:meth:`SimConfig.set_s3_config` and
   :py:meth:`SimConfig.add_parquet_s3_config`.

   :param str bucket: S3 bucket name.
   :param str provider: ``"s3compatible"`` or ``"aws"``.
   :param str endpoint_url: S3 endpoint URL (not required for AWS).
   :param str access_key: Access key.
   :param str secret_key: Secret key.
   :param str region: AWS region (default ``"us-east-1"``).

Domain Objects
--------------

Panel
~~~~~

.. py:class:: Panel

   Antenna panel configuration. Create via the static factory methods
   below -- do not instantiate directly.

   .. py:staticmethod:: create_panel(antenna_elements: list[str], frequency_mhz: float, vertical_spacing: float = 0.5, vertical_num: int = 1, horizontal_spacing: float = 0.5, horizontal_num: int = 2, dual_polarized: bool = True, roll_first: float = 0.0, roll_second: float = 90.0) -> Panel

      Create a panel from antenna element names.

      *antenna_elements* accepts built-in pattern name constants
      (e.g. ``Panel.THREE_GPP_38901``, ``Panel.ISOTROPIC``) or custom
      file paths (e.g. ``"path/to/pattern.csv"``).

      Built-in constants: ``Panel.ISOTROPIC``,
      ``Panel.INFINITESIMAL_DIPOLE``, ``Panel.HALFWAVE_DIPOLE``,
      ``Panel.REC_MICROSTRIP_PATCH``, ``Panel.THREE_GPP_38901``,
      ``Panel.POLARIZED_ISOTROPIC``.

      :param list[str] antenna_elements: Antenna element names or file paths.
      :param float frequency_mhz: Reference frequency in MHz.
      :param float vertical_spacing: Vertical spacing in wavelengths.
      :param int vertical_num: Number of vertical elements.
      :param float horizontal_spacing: Horizontal spacing in wavelengths.
      :param int horizontal_num: Number of horizontal elements.
      :param bool dual_polarized: Whether the panel is dual-polarized.
      :param float roll_first: First polarization roll angle (degrees).
      :param float roll_second: Second polarization roll angle (degrees).
      :rtype: Panel

   .. py:staticmethod:: create_panel_from_file(panel_file_path: str) -> Panel

      Create a file-based panel from a CSV or FFD file. The panel
      configuration is entirely defined by the file.

      :param str panel_file_path: Path to the panel definition file.
      :rtype: Panel

   .. py:method:: id() -> int

      Return the panel ID (assigned when added to a config).

   .. rubric:: Mutators

   The setters below mutate an existing :py:class:`Panel`. They are intended
   for editing a config loaded via :py:meth:`SimConfig.from_yaml_file`.

   For example:

   .. code-block:: python

      panel = config.get_panel(config.get_default_ru_panel_id())
      panel.set_antenna_elements([AntennaElement.Isotropic])

   None of the setters are valid on a file-based panel (one created via
   :py:meth:`Panel.create_panel_from_file`); calling any of them on such
   a panel raises ``RuntimeError``. Setters that re-run the panel
   invariant check (``set_antenna_elements``, ``set_panel_size``)
   provide a strong exception guarantee: if validation fails, the panel
   reverts to its previous state.

   .. py:method:: set_antenna_elements(elements: list[AntennaElement])
                  set_antenna_elements(names: list[str])

      Replace the antenna element list. Two forms are accepted:

      - A list of :class:`AntennaElement` enum values.
      - A list of strings: built-in pattern name constants
        (``Panel.THREE_GPP_38901``, ``Panel.ISOTROPIC``, ...) or custom
        pattern file paths. Empty strings are rejected.

      Re-runs the full panel invariant check, so the new list must be
      consistent with the current array shape: either a single element
      (broadcast to every antenna) or exactly
      ``vertical_num * horizontal_num * (2 if dual_polarized else 1)``
      entries.

      :param list[AntennaElement] elements: Antenna element enum values.
      :param list[str] names: Antenna element names or file paths.
      :raises RuntimeError: If the panel is file-based, or the list
         size does not match the panel shape.

   .. py:method:: set_frequency(mhz: float)

      Set the panel reference frequency in MHz.

      Does not change the stored mm spacing: a real panel has a fixed
      physical element spacing and only its wavelength ratio changes
      with frequency. To re-derive the spacing at the new frequency,
      call :py:meth:`set_spacing_wavelengths` afterwards.

      :param float mhz: Reference frequency in MHz (must be > 0).
      :raises RuntimeError: If the panel is file-based, or *mhz* is
         not positive.

   .. py:method:: set_spacing_wavelengths(vertical_wavelengths: float, horizontal_wavelengths: float)

      Set the element spacings in wavelengths at the current reference
      frequency. Stored internally as millimeters.

      :param float vertical_wavelengths: Vertical spacing in wavelengths.
      :param float horizontal_wavelengths: Horizontal spacing in wavelengths.
      :raises RuntimeError: If the panel is file-based, or either
         spacing is not positive.

   .. py:method:: set_panel_size(vertical_num: int, horizontal_num: int, dual_polarized: bool)

      Set the array shape (vertical x horizontal element counts) and
      whether the panel is dual-polarized.

      Re-runs the full panel invariant check, so the current antenna
      element list must still be size-compatible with the new shape.

      :param int vertical_num: Number of vertical elements (must be > 0).
      :param int horizontal_num: Number of horizontal elements (must be > 0).
      :param bool dual_polarized: Whether the panel is dual-polarized.
      :raises RuntimeError: If the panel is file-based, the counts are
         non-positive, or the antenna element list does not match the
         new shape.

   .. py:method:: set_roll_angles(first_deg: float, second_deg: float)

      Set the polarization roll angles in degrees.

      :param float first_deg: First polarization roll angle (degrees).
      :param float second_deg: Second polarization roll angle (degrees).
      :raises RuntimeError: If the panel is file-based.

RU (Radio Unit)
~~~~~~~~~~~~~~~

.. py:class:: RU

   Radio Unit. Create via :py:meth:`Nodes.create_ru`.

   YAML emission includes ``aerial_gnb_fft_size`` and
   ``aerial_gnb_subcarrier_spacing`` (kHz).

   .. py:method:: id() -> int

      Return the RU ID.

   .. py:method:: frequency() -> float

      Return carrier frequency in MHz.

   .. py:method:: fft_size() -> int

      Return the FFT size. Emitted as ``aerial_gnb_fft_size``.

   .. py:method:: subcarrier_spacing() -> float

      Return the subcarrier spacing in kHz. Emitted as
      ``aerial_gnb_subcarrier_spacing``.

   .. py:method:: panel_id() -> int

      Return the ID of the panel assigned to this RU.

      For an RU retrieved via :py:meth:`SimConfig.get_ru` this is
      always non-zero: :py:meth:`SimConfig.add_ru` resolves an unset
      (``0``) value to the current default RU panel before storing the
      RU. The accessor only returns ``0`` on a freshly constructed RU
      that has not yet been added to a config.

   .. py:method:: set_position(position: Position)

      Set the RU position (georeferenced, or Cartesian in meters).

   .. py:method:: set_height(height_m: float)

      Set the height in meters of the antenna panel's centroid above the
      mounting surface: the roof or terrain top a 2D position projects to,
      or the point a 3D position gives (the terrain plus *alt*, or *z*).
      Emitted as ``aerial_gnb_height``.

   .. py:method:: set_radiated_power(power_dbm: float)

      Set radiated power in dBm: the total over every element and
      polarization of the panel. The stored channel (CIR taps, CFR, ray-path
      amplitudes) carries this power. The ray tracer computes a unit-power
      channel (1 W per element and polarization) and the simulator multiplies
      every output of a trace by sqrt(P / elements / polarizations), with P in
      W, before anything is stored or sent.

   .. py:method:: set_mech_azimuth(deg: float)

      Set mechanical azimuth in degrees.

   .. py:method:: set_mech_tilt(deg: float)

      Set mechanical tilt in degrees.

   .. py:method:: set_frequency(mhz: float)

      Set the RU carrier frequency in MHz.

      Only this RU's emitted ``aerial_gnb_carrier_freq`` is updated.

      :param float mhz: Carrier frequency in MHz (must be > 0).
      :raises ValueError: If *mhz* is not positive.

   .. py:method:: set_fft_size(size: int)

      Set the FFT size. Emitted as ``aerial_gnb_fft_size``.

      :param int size: FFT size (must be > 0).
      :raises ValueError: If *size* is not positive.

   .. py:method:: set_subcarrier_spacing(scs_khz: float)

      Set the subcarrier spacing in kHz. Emitted as
      ``aerial_gnb_subcarrier_spacing``.

      :param float scs_khz: Subcarrier spacing in kHz (must be > 0).
      :raises ValueError: If *scs_khz* is not positive.

   .. py:method:: assign_panel(panel: Panel)

      Assign a specific panel to this RU, overriding the default.

UE (User Equipment)
~~~~~~~~~~~~~~~~~~~

.. py:class:: UE

   User Equipment. Create via :py:meth:`Nodes.create_ue`.

   .. py:method:: id() -> int

      Return the UE ID.

   .. py:method:: add_waypoint(position: Position, speed: float = 0.0, pause_duration: float = 0.0, azimuth_offset: float = 0.0)

      Add a waypoint. At least one waypoint is required before calling
      :py:meth:`SimConfig.add_ue` (unless using a GPX source).
      Waypoints for the same UE must all have the same dimensionality;
      adding a 2D waypoint to a 3D UE, or a 3D waypoint to a 2D UE,
      raises.

      A 2D waypoint is placed on the outdoor surface under it, the roof
      when it lies in a building footprint, and a UE with any 2D waypoint
      in a footprint is kept static at its first waypoint (its other
      waypoints and its speed are dropped); an indoor position or a flying
      UE needs 3D waypoints, whose height is kept.

      :param Position position: Waypoint position (georeferenced, or
         Cartesian in meters).
      :param float speed: Speed in m/s.
      :param float pause_duration: Pause duration in seconds.
      :param float azimuth_offset: Azimuth offset in degrees.

   .. py:method:: clear_waypoints()

      Remove all waypoints from this UE.

   .. py:method:: set_radiated_power(power_dbm: float)

      Set UE radiated power in dBm.

   .. py:method:: assign_panel(panel: Panel)

      Assign a specific panel to this UE, overriding the default.

   .. py:method:: set_manual(manual: bool)

      Set manual mode for this UE.

Factory
-------

Nodes
~~~~~

.. py:class:: Nodes

   Factory for creating RU and UE objects.

   .. py:staticmethod:: create_ru(ru_id: int, frequency_mhz: float = 3600.0, radiated_power_dbm: float = 43.0, *, fft_size: int = 4096, scs_khz: float = 30.0) -> RU

      Create a Radio Unit.

      The returned RU emits ``aerial_gnb_fft_size`` and
      ``aerial_gnb_subcarrier_spacing`` (kHz) in the YAML.

      :param int ru_id: RU identifier (must be > 0).
      :param float frequency_mhz: Carrier frequency in MHz.
      :param float radiated_power_dbm: Radiated power in dBm.
      :param int fft_size: FFT size (default 4096).
      :param float scs_khz: Subcarrier spacing in kHz (default 30.0).
      :rtype: RU

   .. py:staticmethod:: create_ue(ue_id: int, radiated_power_dbm: float = 26.0) -> UE

      Create a User Equipment.

      :param int ue_id: UE identifier (must be in [1, 10000]).
      :param float radiated_power_dbm: Radiated power in dBm.
      :rtype: UE

Configuration Builder
---------------------

SimConfig
~~~~~~~~~

.. py:class:: SimConfig(scene_url: str, mode: SimMode = SimMode.EM, asset_config_path: str = "")

   High-level configuration builder for AODT simulations.

   :param str scene_url: Scene URL -- S3 key prefix or local path.
   :param SimMode mode: Simulation mode (default ``EM``).
   :param str asset_config_path: Path to ``assets.yml`` (**required**).
   :raises RuntimeError: If *asset_config_path* is empty or cannot be loaded.

.. py:staticmethod:: SimConfig.from_yaml_file(file_path: str) -> SimConfig

   Load an existing complete YAML config file into an editable
   :class:`SimConfig`.

   The import path reads asset defaults from the YAML ``sim.*.default`` keys
   and does not require an ``assets.yml`` path. The returned object can be
   edited with the normal builder API, for example :py:meth:`get_ru`,
   :py:meth:`get_ue`, :py:meth:`add_ue`, etc.

   Import is semantic rather than byte preserving: comments, YAML scalar
   style, anchors, duplicate keys, and original ordering are not preserved.

   Import assumes the YAML file is generated by this client library.

   :param str file_path: Path to the YAML config file.
   :raises RuntimeError: If the file cannot be opened, parsed, or imported.

Global Settings
^^^^^^^^^^^^^^^

.. py:method:: SimConfig.set_simulation_id(simulation_id: str)

   Set the simulation ID (used as DB name and identifier).

.. py:method:: SimConfig.set_db(db_host: str = "localhost", db_port: int = 9000, db_author: str = "aerial", db_notes: str = "")

   Set database connection parameters.

.. py:method:: SimConfig.set_num_batches(batches: int)

   Set number of simulation batches (must be > 0).

.. py:method:: SimConfig.set_timeline(duration: float = None, interval: float = None, slots_per_batch: int = None, realizations_per_slot: int = None)

   Set simulation timeline. Provide **either** *duration*/*interval* or
   *slots_per_batch*/*realizations_per_slot* -- not both.

.. py:method:: SimConfig.set_seed(seed: int = 0)

   Enable deterministic seeding for mobility.

.. py:method:: SimConfig.add_tables_to_db(table: DBTable)

   Add a result table to persist in the database. Omitting this call
   emits ``opt_in_tables: []`` (no CIR/CFR/raypath ClickHouse writes).
   ``export_results()`` requires these tables to have been persisted first.

.. py:method:: SimConfig.clear_opt_in_tables()

   Clear the result-table persist allow-list. Emitted YAML has
   ``opt_in_tables: []``.

.. py:method:: SimConfig.add_table_option(table_name: str, option: str)

   Set an option for an opt-in table (e.g.
   ``add_table_option("raypaths", "full")``).

   The ``raypaths`` option selects the rows of the ``raypaths`` table when
   every antenna pair is traced (fast mode off): ``"full"`` (the default)
   writes each path for every element pair, ``"first"`` writes it for
   antenna element pair ``(0, 0)`` only. In fast mode the solver traces one
   centre path per RU-UE pair and derives the per-pair records from it, so
   the table holds the centroid rays -- one row per path per RU-UE pair,
   written as element pair ``(0, 0)`` and carrying the centre path's own
   amplitude -- whatever the option says; the setup log states this, and
   ``"full"`` does not apply. The ``cirs`` and ``cfrs`` tables are per
   element pair in both modes.

.. py:method:: SimConfig.set_db_worker_mode(mode: str)

   Select where the simulation runs the result-table inserts. Emitted as
   ``db.worker_mode`` in the YAML output. ``"thread"`` (the simulation's
   default) runs the inserts on worker threads of the simulation process,
   reading the results without copying them. ``"process"`` runs them in
   forked worker processes: slower, because the results are copied to each
   worker, but a fault inside an insert does not stop the simulation. Any
   other value raises ``ValueError``. The key is written only after this
   call, so a configuration that never calls it emits the same YAML as
   before. ``SimConfig.get_db_worker_mode()`` returns the mode set or
   read from a YAML file, ``""`` when there is none.

.. py:method:: SimConfig.set_s3_config(s3_config: S3Config)

   Set the global S3 config (**required**). Emitted as
   ``db.s3_config`` in the YAML output.

.. .. py:method:: SimConfig.set_bbox_window(points: list[Position])

..    Set the GIS bounding-box window. ``SimConfig.set_bbox_window``
..    accepts only 2D points and raises on 3D ``Position`` values.

.. py:method:: SimConfig.enable_parquet_export(timesteps_per_file: int = 100, compression: str = "zstd", max_workers: int = 2, verify_exports: bool = True)

   Enable Parquet export to S3.

.. py:method:: SimConfig.disable_parquet_export()

   Disable Parquet export.

.. py:method:: SimConfig.add_parquet_s3_config(s3_config: S3Config, nodes: list[str] = ["node1"], use_ssl: bool = False)

   Add an S3 storage config for Parquet export.

.. py:method:: SimConfig.set_parquet_iceberg(catalog_type: str = "rest", catalog_uri: str = "http://nessie:19120/iceberg", catalog_name: str = "default", aws_region: str = "", nessie_ref: str = "main")

   Configure an Apache Iceberg catalog for Parquet export.

.. py:method:: SimConfig.set_ray_tracing_model(diffuse_type: DiffusionModel = DiffusionModel.LAMBERTIAN, interactions: int = 5, max_num_paths_per_ant_pair: int = 1000, emitted_rays_in_thousands: int = 500, fast_mode: bool = True, max_num_transmissions: int = 10, rx_sphere_radius_m: float = 2.0)

   Set EM ray tracing solver parameters.

   ``fast_mode`` is on by default: the solver traces the receiver centres
   and derives the per-antenna-pair records from those centre paths, and
   the symbols after the first in a slot reuse the first symbol's paths
   at each symbol's pose. Visibility is decided at the panel centre and
   the element patterns and coefficients are taken at the centre pose.
   Pass ``fast_mode=False`` to trace every antenna pair at every symbol
   (slow mode); the configuration file carries the choice as the Scenario
   attribute ``sim_em_fast_mode`` and the setup log names the mode that
   ran. Duration/interval runs sample one symbol per slot in both modes.

   ``max_num_transmissions`` must be in ``[0, 10]``.
   ``rx_sphere_radius_m`` must be in ``[0.1, 2.0]``.

   Generated Scenario YAML always emits ``sim_em_sphere_radius``. Omitting
   the new argument still writes the aligned default ``2.0``, which
   overrides a different asset-authored radius.

.. py:method:: SimConfig.set_em_solver_footprint(truncation_scope: TruncationScope = TruncationScope.COMMON_SET, vram_budget_bytes: int = 0)

   Set EM solver footprint controls.

   ``vram_budget_bytes`` must be non-negative. Zero selects automatic
   device-memory sizing.

.. py:method:: SimConfig.set_ray_tracing_diagnostics(write_truncation_receipts: bool = True)

   Set ray tracing diagnostic options.

   Truncation receipts are INFO logs in slow mode and a no-op in fast
   mode. Subscribe with ``DigitalTwinClient.start_server_log_streaming``
   to observe them from the client; they still appear in the server log
   if nobody is subscribed.

Thirteen further solver knobs have no builder method: they are authored
directly, as Scenario attributes of the configuration file or as the
matching ``sim:em:`` attributes of a stage. The solver reads all thirteen
once, when it is built, and refuses a later call that changes them.

* ``sim_em_edge_min_dihedral_deg`` -- the smallest angle between two faces,
  in degrees, that makes their shared edge a diffracting edge. Must be in
  ``[1, 89]``; default ``5.0``. Raise it per map when the tessellation
  folds of a curved or jittered facade produce spurious diffraction taps.
* ``sim_em_edge_capsule_radius_cm`` -- the radius of the detector cylinder
  around every diffracting edge chain, in centimeters. Must be in
  ``[10, 2000]``; default ``200.0``. It is the discovery window: a wider
  one finds more weak paths on short creases and costs trace time.
* ``sim_em_edge_capsule_radius_max_cm`` -- the largest radius that same
  cylinder may reach as it grows with the length of the ray that arrives,
  in centimeters. Must be ``0`` or in ``[10, 2000]``; default ``500.0``.
  ``0``, or any value at or below the radius above, is the fixed cylinder
  of the releases before the window: the growth only changes which distant
  edges a fixed ray budget discovers, never the geometry or the amplitude
  of a path once discovered.
* ``sim_em_rx_sphere_radius_max_cm`` -- the largest radius the receiver
  detector may reach as it grows with the length of the ray that arrives,
  in centimeters. Must be ``0`` or in ``[10, 500]``; default ``500.0``.
  ``0``, or any value at or below ``sim_em_sphere_radius``, is the sphere
  of the releases before the window. A joint solve of many receivers stays
  equal to the individual solves either way.
* ``sim_em_aimed_los_rays`` -- whether one line-of-sight probe per receiver
  is cast beside the ray lattice: ``1`` (the default) casts it, ``0`` is
  the sampling of the releases before it. The probe reaches only its own
  receiver, spawns nothing and ends at the first surface it meets, so it
  adds the line-of-sight record of every unoccluded link at any ray budget
  and changes nothing else.
* ``sim_em_relaunch_election`` -- whether one exact relaunch is solved per
  discovered interaction chain and receiver: ``1`` (the default) lets the
  ray with the smallest launch rank relaunch and skips the duplicates,
  ``0`` relaunches on every crossing. The delivered path set is the same
  either way; what changes is how much work a dense receiver set costs.
* ``sim_em_scatter_first_reflections`` -- how many specular reflections may
  follow the diffuse scatter that STARTS a chain. Must be ``-1`` or in
  ``[0, 5]``, the bounce budget the solver is built with; default ``1``.
  ``1`` one reflection, ``k`` up to ``k`` of them, ``-1`` any depth that
  budget allows, ``0`` leaves the class out, which is the program before
  the field. The class is built from the receiver side and costs passes of
  its own; one reflection carries most of it.
* ``sim_em_building_contact_tol_cm`` -- the distance, in centimeters, within
  which two building surfaces are read as touching. Must be ``0`` or in
  ``[1, 100]``; default ``20.0``. A piece of a diffracting edge chain that
  another mesh covers, continues flat or buries keeps no detector, so the
  geometry a run discovers matches the shapes that were delivered; ``0``
  leaves every piece a detector, the program before the field. The edge
  records themselves are exported unchanged either way.
* ``sim_em_building_inside_guard`` -- what a ray that crossed a wall does
  with the faces of OTHER buildings until it leaves the mesh it entered:
  ``2`` (the default) skips them and reads two walls within the contact
  tolerance as one, ``1`` the same without that party-wall rule, ``0`` the
  program before the field. ``2`` needs a contact tolerance above ``0``.
  Interpenetrating and touching shells otherwise charge a path for walls
  that are not there.
* ``sim_em_truncation_policy`` -- the order in which candidate paths are
  admitted when the per-antenna-pair cap binds: ``0`` weighted stable,
  ``1`` non-diffuse first, ``2`` strongest power. The default is ``2``,
  which is also the ranking of releases from before the policy existed.
* ``sim_em_keller_exact_children`` -- whether the exact diffraction paths
  toward each receiver are solved at every diffraction record, beside the
  sampled diffraction fan: ``1`` (the default) solves them, ``0`` keeps the
  sampled fan only, the program before the children. They add the direct
  diffraction paths a fixed ray budget misses and keep every path the fan
  finds.
* ``sim_em_diffraction_coefficient`` -- the wedge diffraction coefficient
  of every diffraction record: ``1`` (the default) the exact-weight
  impedance-wedge coefficient, ``0`` the weight-free coefficient of the
  releases before it, kept for comparison. Only records that carry a
  diffraction change; line-of-sight, reflected and scattered records are
  the same either way.
* ``sim_em_diffuse_after_reflections`` -- after how many specular
  reflections a wall hit may still end a chain in one diffuse scatter
  toward each receiver. Must be ``-1`` or in ``[0, 5]``, the bounce budget
  the solver is built with; default ``-1``, any depth that budget allows.
  ``0`` is the first surface hit only, the program before the field, and
  ``k`` allows up to ``k`` reflections before the scatter. A chain that
  crossed a wall or a canopy, or met a diffracting edge, keeps the
  first-hit rule.

A value left out keeps the solver's own default, so a configuration that
names none of them runs the program it ran before they were readable.

.. py:method:: SimConfig.enable_wideband()

   Enable wideband simulation (automatically enabled when adding
   ``DBTable.CFRS``).

Panel Management
^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.set_default_panel_ru(panel: Panel)

   Set the default RU panel (assigns ID 2). Must be called before
   adding any RU or UE.

.. py:method:: SimConfig.set_default_panel_ue(panel: Panel)

   Set the default UE panel (assigns ID 1). Must be called before
   adding any RU or UE.

.. py:method:: SimConfig.add_panel(panel: Panel)

   Add an additional panel (auto-assigns an ID).

.. py:method:: SimConfig.get_default_ru_panel_id() -> int

   Return the ID of the panel registered as the default RU panel
   (the YAML field ``sim_gnb_panel_type``). Useful when re-editing a
   config loaded via :py:meth:`SimConfig.from_yaml_file`::

      panel = config.get_panel(config.get_default_ru_panel_id())
      panel.set_antenna_elements([AntennaElement.Isotropic])

   .. note::

      The underlying field is value-initialized (``2``), so a non-zero
      return value does not by itself imply that a Panel with that ID
      has been added to the config yet. This is safe on configs loaded
      via :py:meth:`SimConfig.from_yaml_file` (the import populates real
      panels and defaults), but a brand-new ``SimConfig()`` may report
      an ID that does not yet correspond to any registered panel.

.. py:method:: SimConfig.get_default_ue_panel_id() -> int

   Return the ID of the panel registered as the default UE panel
   (the YAML field ``sim_ue_panel_type``). See
   :py:meth:`get_default_ru_panel_id` for caveats on default
   initialization.

Network Node Management
^^^^^^^^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.add_ru(ru: RU)

   Add an RU to the configuration. The assigned panel must already
   exist.

.. py:method:: SimConfig.add_ue(ue: UE)

   Add a UE to the configuration. At least one waypoint or GPX
   source must be set.

.. py:method:: SimConfig.get_ru(ru_id: int) -> RU

   Get a mutable reference to an RU by ID.

.. py:method:: SimConfig.get_ue(ue_id: int) -> UE

   Get a mutable reference to a UE by ID.

.. py:method:: SimConfig.get_panel(panel_id: int) -> Panel

   Get a mutable reference to a Panel by ID.

.. py:method:: SimConfig.get_ru_ids() -> list[int]

   Return the IDs of all RUs currently added to the config. The order
   reflects the underlying hash map and must be treated as
   unspecified.

.. py:method:: SimConfig.get_ue_ids() -> list[int]

   Return the IDs of all UEs currently added to the config (order
   unspecified).

.. py:method:: SimConfig.get_panel_ids() -> list[int]

   Return the IDs of all Panels currently added to the config (order
   unspecified).

.. py:method:: SimConfig.remove_ue(ue_id: int)

   Remove a UE from the configuration.

.. py:method:: SimConfig.clear_waypoints(ue_id: int)

   Clear all waypoints for a given UE.

.. py:method:: SimConfig.add_ues_from_gpx(gpx_src: str, ue_ids: list[int], use_pathfinding: bool = True)

   Create UEs driven by a GPX file. Use :py:meth:`SimConfig.get_ue`
   to customize individual UEs afterwards.

Procedural UEs and Urban Mobility
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.add_spawn_zone(points_ccw: list[Position])

   Add a spawn zone for procedural UEs as a counter-clockwise
   polygon. ``SimConfig.add_spawn_zone`` accepts only 2D points and
   raises on 3D ``Position`` values; Cartesian points are in meters.
   At start-up AODT warns when the zone gives a procedural UE less than
   one receiver-sphere footprint (``pi * sim_em_sphere_radius**2``) of
   area; such a layout is simulated as given.

.. py:method:: SimConfig.set_num_procedural_ues(num: int)

   Set number of procedural UEs.

.. py:method:: SimConfig.set_perc_indoor_procedural_ues(perc: float)

   Set percentage of indoor procedural UEs (0--100).

.. py:method:: SimConfig.set_ue_speed(min_speed: float, max_speed: float)

   Set speed range for procedural UEs in m/s.

.. py:method:: SimConfig.enable_urban_mobility(vehicles: int)

   Enable urban mobility simulation with the given number of
   vehicles.

Vegetation
^^^^^^^^^^

.. py:method:: SimConfig.enable_vegetation(geojson_path: str = "")

   Enable vegetation rendering from GeoJSON data. If *geojson_path*
   is omitted, a default is derived from the scene URL as
   ``<scene_url>/sim/vegetation.geojson``. Enabled vegetation also emits
   ``gis.vegetation.vegetation_asset_path`` from the required
   ``vegetation_assets`` entry in ``assets.yml``.

   The call sets ``gis.vegetation.active``, which controls the pipeline's
   tree generation: the trees of the GeoJSON replace the trees the map
   carries. It does not filter the map: without the call no tree is
   generated, and trees already in the map are still read and simulated.

Material Calibration
^^^^^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.add_material_definition(file: str, target: GeoTargets)

   Add a material calibration definition file.

   The definition files are loaded after the section's ``default`` file, in
   the order added, and a material's id is its position in that order. A
   name that an earlier file already defines is replaced by the later
   file's definition and keeps the earlier id, so an assignment or a map
   tag that refers to it gets the later definition.

.. py:method:: SimConfig.add_material_assignment(file: str, target: GeoTargets)

   Add a material assignment file: ``GeoTargets.BLDG`` appends it to
   ``sim.Materials.calibration.assignment``, ``GeoTargets.VEG`` to
   ``sim.VegetationMaterials.calibration.assignment``.

   The file is a JSON object that maps a surface hash to a material name,
   ``{"<GlobalSurfaceHash>": "<material name>"}``. The key is the
   ``primvars:GlobalSurfaceHash`` of a map triangle, or the
   ``vegetation:MaterialHash`` of a vegetation instance. The name may be any
   material of the section's ``default`` file, such as the standard
   ``concrete``, ``brick`` or ``glass``, or of an added definition file; an
   unknown name fails the run. The file does not have to come from a
   calibration run: it can be written by hand, and the viewer's
   "Material Assignment" button exports one for the buildings you assign.
   ``examples/material_assignment_example.json`` is a template.

   Each call adds one file. The files are applied in the order added, and
   for a hash present in several files the later file wins. A calibration
   run lists its own assignment file last, so its result takes precedence.

   A triangle whose hash has no entry uses the first material of the
   section's ``default`` file (``concrete`` in the standard set). The run
   then logs one WARNING that names this fallback material and counts such
   triangles for buildings, interiors and terrain; vegetation instances
   without an entry get a WARNING of their own. Interior triangles (floor
   slabs) use ``concrete_floor`` instead when the loaded set has it. A
   ``primvars:MaterialTag`` value that is not in the loaded set does not stop
   the run: its triangles take the same default and a WARNING names the
   prim and the tags.

Calibration Run Configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.set_calibration_targets(materials: bool, veg_materials: bool, rus: bool, rus_beams: bool, ues: bool)

   Set the calibration target flags. Call this before the other
   calibration run configuration methods.

   :param bool materials: Calibrate building materials.
   :param bool veg_materials: Calibrate vegetation materials.
   :param bool rus: Calibrate RU angles.
   :param bool rus_beams: Calibrate RU beam settings.
   :param bool ues: Calibrate UE angles.

.. py:method:: SimConfig.add_calibration_measurement(ru_id: int, ue_id: int, measurement_file: str)

   Add one measured RU/UE link used as a calibration reference.
   *measurement_file* must be non-empty. At least one measurement is
   required before exporting a calibration YAML.

   :param int ru_id: RU ID for the measured link.
   :param int ue_id: UE ID for the measured link.
   :param str measurement_file: Measurement CSV path.

.. py:method:: SimConfig.set_calibration_timeline(start: int = 0, step: int = 1, end: int = None)

   Set the time indices used for calibration. *step* must be positive.

   :param int start: First time index.
   :param int step: Time index stride.
   :param int end: Optional final time index.

.. py:method:: SimConfig.set_calibration_output(folder_key: str)

   Set the calibration output S3 folder key under the configured bucket.
   The folder key must be non-empty and is required before exporting a
   calibration YAML.

.. py:method:: SimConfig.set_calibration_codebook(path: str)

   Set a fixed RU codebook for calibration, emitted as
   ``cal.beams.codebook.path``.

   One codebook serves every RU. Its per-element complex weights are used
   verbatim by the forward and nothing about the beams is learned, so
   ``set_calibration_targets(rus_beams=False)`` is expected. When the
   measurement files carry beam ids, calibration warns and turns ``rus_beams``
   off otherwise. When none of them does, the codebook is ignored with a
   warning. RU angle training (``rus``) stays as configured.

   :param str path: Codebook CSV, a file on the sim server or an S3 key in the run bucket.
   :raises ValueError: If *path* is empty.

Building RF Attributes
^^^^^^^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.set_bldg_exterior_attr(activate_rf: bool, activate_diffraction: bool, activate_diffusion: bool, activate_transmission: bool, diffuse_surface_element_area: float = None, building_ids: list[str] = [])

   Convenience wrapper to set RF attributes for exterior buildings.

   :param bool activate_rf: Enable RF mesh for exterior surfaces.
   :param bool activate_diffraction: Enable diffraction.
   :param bool activate_diffusion: Enable diffusion.
   :param bool activate_transmission: Enable transmission.
   :param float diffuse_surface_element_area: Diffuse surface element area in m\ :sup:`2`.
   :param list[str] building_ids: Building IDs to target. Empty list = all buildings.

.. py:method:: SimConfig.set_bldg_interior_attr(activate_rf: bool, activate_diffraction: bool, activate_transmission: bool, building_ids: list[str] = [])

   Convenience wrapper to set RF attributes for interior buildings.

   :param bool activate_rf: Enable RF mesh for interior surfaces.
   :param bool activate_diffraction: Enable diffraction.
   :param bool activate_transmission: Enable transmission.
   :param list[str] building_ids: Building IDs to target. Empty list = all buildings.

Bulk Updates (advanced)
^^^^^^^^^^^^^^^^^^^^^^^

.. py:method:: SimConfig.set_ues_height(height_m: float, ids: list[int] = [])

   Set UE height for selected UEs: the height in meters of the receiver
   centroid above the mounting surface (the UE's route point). Empty
   *ids* = all UEs.

.. py:method:: SimConfig.set_ues_power(radiated_power_dbm: float, ids: list[int] = [])

   Set UE radiated power for selected UEs.

.. py:method:: SimConfig.set_rus_power(radiated_power_dbm: float, ids: list[int] = [])

   Set RU radiated power for selected RUs.

.. TODO: not exposed to users in 1.5
.. .. py:method:: SimConfig.set_attributes(prim_type: str, ids: list, attributes: dict)

..    Set arbitrary attributes on a named sim section. *prim_type* is
..    one of ``"RUs"``, ``"UEs"``, ``"Panels"``,
..    ``"Materials"``, ``"VegetationMaterials"``, ``"BldgExterior"``,
..    ``"BldgInterior"``. *ids* uses ``int`` for node types and ``str``
..    for material and building types. Empty list = wildcard.

Output
^^^^^^

.. py:method:: SimConfig.to_dict() -> dict

   Convert the configuration to a nested Python dictionary,
   compatible with ``OmegaConf.save()``.

   :raises RuntimeError: If typed RUs do not share the same FFT size, subcarrier spacing, and carrier frequency.
