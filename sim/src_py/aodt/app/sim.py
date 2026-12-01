# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Main simulation app."""

import asyncio
import logging
import signal
import sys
import os
import traceback
from types import FrameType
from typing import Optional, Tuple
import argparse
from aodt.connector.omni_messages import StateHandlers
from aodt.sim.sim_entrypoint import (
    handle_attach_worker_request,
    handle_attach_worker_decision,
    handle_detach_worker_request,
    handle_write_db_and_assets_request,
    handle_open_scene_request_stage,
    handle_open_scene_request_sim,
    handle_antenna_panels_request,
    handle_active_element_patterns_request_stage,
    handle_active_element_patterns_request_sim,
    handle_mobility_request_stage,
    handle_mobility_request_sim,
    handle_db_update_request,
    handle_start_sim_request_stage,
    handle_start_sim_request_sim,
    handle_pause_sim_request,
    handle_stop_sim_request,
    handle_sim_cleanup,
    handle_create_scatterer_prim_request,
    handle_create_ue_prim_request,
)
from aodt.emsolver import supported_cuda_architectures  # type: ignore[attr-defined]
from aodt.utils.cuda_checks import (
    cuda_compute_capability_is_supported,
    get_cuda_compute_capability,
    log_gpu_mem_usage,
    setup_cuda_device,
)
from aodt.logger.log import (
    setup_colored_log_level,
    teardown_colored_logger,
)
from aodt.sim.db_replay import replay_sim_from_db
from aodt.sim.sim_headless import sim_headless_entrypoint
from aodt.stage.db_reader import configure_clickhouse_log_level
from aodt.fetcher.s3_handler import configure_s3_log_level
from aodt.database import DBSettings  # type: ignore[attr-defined]
from aodt.dt_server.server import handle_dt_server_grpc


class ShutdownCoordinator:
    """Coordinates shutdown of all components."""

    def __init__(self) -> None:
        """Initialize the shutdown coordinator."""
        self._shutdown_event = asyncio.Event()
        self._shutdown_requested = False

    @property
    def shutdown_requested(self) -> bool:
        """Return True if shutdown has been requested."""
        return self._shutdown_requested

    def request_shutdown(self) -> None:
        """Request shutdown."""
        if not self._shutdown_requested:
            self._shutdown_requested = True
            self._shutdown_event.set()

    async def wait_for_shutdown(self) -> None:
        """Wait for shutdown to be requested."""
        await self._shutdown_event.wait()

    async def shutdown(self) -> None:
        """Perform shutdown of all components."""
        if not self._shutdown_requested:
            return

        logging.info("Starting shutdown...")
        teardown_colored_logger(logging.getLogger())
        logging.info("aodt.app.sim shutdown completed")


# Global shutdown coordinator
shutdown_coordinator = ShutdownCoordinator()
_SIGNAL_COUNT = 0


def _stop_simulation() -> None:
    """Signal to stop omniclient thread."""
    shutdown_coordinator.request_shutdown()


def _signal_handler(signum: int, _: Optional[FrameType] = None) -> None:
    """
    Handle various system signals for termination and crash reporting.

    Args:
        signum: The signal number being handled

    This handler manages:
    - SIGTERM/SIGINT: shutdown
    - SIGSEGV: Stack trace printing before abort
    """
    global _SIGNAL_COUNT  # pylint: disable=global-statement

    if signum in (signal.SIGTERM, signal.SIGINT):
        _SIGNAL_COUNT += 1

        # Force exit if multiple signals received
        if _SIGNAL_COUNT >= 2:
            sys.exit(1)

        # Use call_soon_threadsafe to safely request shutdown from signal handler
        try:
            loop = asyncio.get_event_loop()
            loop.call_soon_threadsafe(_stop_simulation)
        except RuntimeError:
            # Event loop not running, call directly
            _stop_simulation()
        sys.stderr.flush()

    elif signum == signal.SIGSEGV:
        logging.info(f"Handling signal number {signum}")
        traceback.print_stack(limit=32)
        sys.stderr.flush()
        os.abort()


def _setup_logging(level: str) -> int:
    """
    Convert string log level to LogLevel enum.

    Args:
        level: String representation of log level

    Returns:
        Corresponding LogLevel enum value or None if invalid
    """
    setup_colored_log_level(level)

    # clickhouse debug logs are overly verbose
    configure_clickhouse_log_level(logging.INFO)

    # s3 debug logs are overly verbose
    configure_s3_log_level(logging.INFO)

    return 0


def _setup_signals() -> int:
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGSEGV, _signal_handler)
    return 0


# pylint: disable-next=too-many-return-statements
def _parse_args() -> Tuple[Optional[argparse.Namespace], int]:
    parser = argparse.ArgumentParser(
        description="AODT simulation app", formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--log",
        "-l",
        default="info",
        choices=["fatal", "error", "warning", "info", "debug", "verbose"],
        help="Log level",
    )
    parser.add_argument("--device", "-d", type=int, default=0, help="CUDA device")

    # Add db_replay group with related arguments
    db_group = parser.add_argument_group("Database Replay Options")
    db_group.add_argument(
        "--db-replay", action="store_true", help="Enable database replay mode"
    )
    db_group.add_argument(
        "--db-host", help="Database host (required if --db-replay is set)"
    )
    db_group.add_argument(
        "--db-name-source", help="Source database name (required if --db-replay is set)"
    )
    db_group.add_argument(
        "--db-name-destination",
        help="Destination database name (defaults to source database name if not specified)",
    )
    db_group.add_argument(
        "--db-port", type=int, default=9000, help="Database port (default: 9000)"
    )
    db_group.add_argument(
        "--db-live-session",
        default="db_replay",
        help="Live session name (only valid if --db-replay is set)",
    )
    db_group.add_argument(
        "--sim-config",
        type=str,
        default="",
        help="File path to the YAML configs for configuring the simulation",
        required=False,
    )

    dt_group = parser.add_argument_group("DT Server Options")
    dt_group.add_argument(
        "--dt-server",
        help="Enable DT server mode",
        action="store_true",
        default=False,
        required=False,
    )
    dt_group.add_argument(
        "--dt-server-port",
        help="DT server gRPC port (default: 50051)",
        type=str,
        default="50051",
        required=False,
    )

    headless_group = parser.add_argument_group("Headless simulation Options")
    headless_group.add_argument(
        "--headless",
        help="Enable headless simulation mode",
        action="store_true",
        default=False,
        required=False,
    )
    headless_group.add_argument(
        "--configs",
        help="Path to the YAML config file for headless simulation",
        type=str,
        required=False,
    )

    try:
        args = parser.parse_args()

        # DT server just provides gRPC service, no need to take any other arguments.
        if args.dt_server:
            return args, 0

        if args.headless and not args.configs:
            logging.error("--configs is required when --headless is enabled")
            return args, 1

        if args.db_replay:
            if not args.db_host:
                logging.error(
                    "--db-host is required when --db-replay or --dt-server is enabled"
                )
                return args, 1
            if not args.db_name_source:
                logging.error(
                    "--db-name-source is required when --db-replay or --dt-server is enabled"
                )
                return args, 1

            if not args.db_name_destination or args.db_name_destination == "":
                logging.debug(
                    f"Did not get argument --db-name-destination so defaulting "
                    f"to source: {args.db_name_source}"
                )
                args.db_name_destination = args.db_name_source

        return args, 0

    except Exception as e:  # pylint: disable=broad-exception-caught
        logging.error(f"Failed to parse command line arguments: {str(e)}")
        return args, 1


def _setup_cuda_device(device: int) -> int:
    if setup_cuda_device(device) != 0:
        return -1

    devices_to_log = [device]
    device_names = [""]
    if log_gpu_mem_usage("Startup", devices_to_log, device_names) is None:
        return -2

    supported_arches = list(supported_cuda_architectures())
    logging.info(f"AODT compiled for CUDA compute capabilities: {supported_arches}")
    cc = get_cuda_compute_capability(device)
    logging.info(f"Device index {device} has compute capability {cc}")
    if not cuda_compute_capability_is_supported(supported_arches, device):
        logging.error(
            f"Device {device} compute capability {cc} is not supported. "
            f"Must be in supported list {supported_arches}."
        )
        return 1

    return 0


# pylint: disable-next=too-many-return-statements, too-many-branches
async def main() -> int:  # noqa: C901
    """
    Run main program entry point.

    Returns:
        Exit code (0 for success, non-zero for failure)
    """
    handlers = StateHandlers(
        on_attach_worker_request=handle_attach_worker_request,
        on_attach_worker_decision=handle_attach_worker_decision,
        on_detach_worker_request=handle_detach_worker_request,
        on_write_db_and_assets_request=handle_write_db_and_assets_request,
        on_open_scene_request_stage=handle_open_scene_request_stage,
        on_open_scene_request_sim=handle_open_scene_request_sim,
        on_antenna_panels_request=handle_antenna_panels_request,
        on_calculate_active_element_patterns_request_stage=(
            handle_active_element_patterns_request_stage
        ),
        on_calculate_active_element_patterns_request_sim=handle_active_element_patterns_request_sim,
        on_mobility_request_stage=handle_mobility_request_stage,
        on_mobility_request_sim=handle_mobility_request_sim,
        on_db_update_request=handle_db_update_request,
        on_start_sim_request_stage=handle_start_sim_request_stage,
        on_start_sim_request_sim=handle_start_sim_request_sim,
        on_pause_sim_request=handle_pause_sim_request,
        on_stop_sim_request=handle_stop_sim_request,
        on_sim_cleanup=handle_sim_cleanup,
        on_create_scatterer_prim_request=handle_create_scatterer_prim_request,
        on_create_ue_prim_request=handle_create_ue_prim_request,
    )

    try:
        args, ret = _parse_args()
        if args is None or ret != 0:
            return ret

        ret = _setup_logging(args.log)
        if ret != 0:
            return ret

        ret = _setup_cuda_device(args.device)
        if ret != 0:
            return ret

        if args.headless:
            with open(args.configs, "r", encoding="utf-8") as f:
                sim_config_yaml_str = f.read()
            ret = sim_headless_entrypoint(sim_config_yaml_str)
            return ret

        if args.dt_server:
            ret = handle_dt_server_grpc(args.dt_server_port, cuda_device_id=args.device)
            return ret

        if args.db_replay:
            db_settings = DBSettings(
                address=args.db_host, name=args.db_name_destination, port=args.db_port
            )
            ret = replay_sim_from_db(
                handlers,
                db_settings,
                args.db_live_session,
                args.db_name_source,
                args.sim_config,
            )
            if ret != 0:
                logging.error(f"replay_sim_from_db returned {ret}")
                return 1

    except KeyboardInterrupt:
        logging.info("Received KeyboardInterrupt, initiating shutdown")
        shutdown_coordinator.request_shutdown()
    finally:
        shutdown_exit_code = 0  # Successful shutdown
        try:
            await asyncio.wait_for(shutdown_coordinator.shutdown(), timeout=15.0)
        except asyncio.TimeoutError:
            logging.error("Shutdown timed out, forcing exit")
            shutdown_exit_code = 1  # Failed shutdown

    return shutdown_exit_code


if __name__ == "__main__":
    _setup_signals()

    try:
        exit_code = asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Received KeyboardInterrupt during startup")
        exit_code = 0  # pylint: disable=invalid-name
    except SystemExit as e:
        # argparse calls sys.exit(2) on missing/invalid arguments; capture
        # its exit code so the finally block logs and exits with the real value.
        exit_code = (  # pylint: disable=invalid-name
            e.code if isinstance(e.code, int) else 1
        )
    except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Unexpected error")
        exit_code = 1  # pylint: disable=invalid-name
    finally:
        logging.info(f"Exiting with code {exit_code}")
        sys.exit(exit_code)
