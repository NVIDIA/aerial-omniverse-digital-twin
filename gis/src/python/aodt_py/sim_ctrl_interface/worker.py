# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entrypoint: starts Temporal workflow and activity workers for GIS service.

Graceful shutdown:
  First SIGINT/SIGTERM  — initiates graceful shutdown (drain in-progress activities).
  Second SIGINT/SIGTERM — OS default handler terminates the process immediately.
"""

import argparse
import asyncio
import concurrent.futures
import logging
import signal
from datetime import timedelta

from temporalio.client import Client
from temporalio.worker import Worker

from aodt_py.sim_ctrl_interface.activity_prepare_map import gis_prepare_map_activity
from aodt_py.sim_ctrl_interface.workflow_prepare_map import GISPrepareMapWorkflow

GIS_TASK_QUEUE = "gis-prepare-map"
DEFAULT_TEMPORAL_HOST = "localhost:7233"
DEFAULT_MAX_CONCURRENT_ACTIVITIES = 2


async def run_worker(
    temporal_host: str,
    max_concurrent_activities: int,
) -> None:
    """Connect to Temporal and run the GIS worker (workflow + activity).

    Registers SIGINT and SIGTERM handlers so the worker drains gracefully
    instead of being hard-killed.
    """
    logging.info(
        "Connecting to Temporal at %s, task_queue=%s,"
        " max_concurrent_activities=%d",
        temporal_host,
        GIS_TASK_QUEUE,
        max_concurrent_activities,
    )
    client = await Client.connect(temporal_host)

    worker = Worker(
        client,
        task_queue=GIS_TASK_QUEUE,
        workflows=[GISPrepareMapWorkflow],
        activities=[gis_prepare_map_activity],
        activity_executor=concurrent.futures.ThreadPoolExecutor(
            max_workers=max_concurrent_activities,
        ),
        max_concurrent_activities=max_concurrent_activities,
    )

    shutdown_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _on_signal(sig: signal.Signals) -> None:
        """Log *sig*, drop custom handlers, and trigger graceful shutdown."""
        logging.info("Received %s — initiating graceful shutdown…", sig.name)
        # Remove custom handlers so a second signal triggers the OS default
        # (immediate termination) — works even if the event loop is stuck.
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(s)
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _on_signal, sig)

    logging.info("GIS worker started. Polling task queue: %s", GIS_TASK_QUEUE)

    async with worker:
        await shutdown_event.wait()
    logging.info("GIS worker shut down gracefully.")


def main() -> None:
    """Parse CLI args and start the GIS worker."""
    parser = argparse.ArgumentParser(
        description="GIS Service Temporal Worker"
    )
    parser.add_argument(
        "--temporal-host",
        default=DEFAULT_TEMPORAL_HOST,
        help=f"Temporal frontend address (default: {DEFAULT_TEMPORAL_HOST})",
    )
    parser.add_argument(
        "--max-concurrent-activities",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_ACTIVITIES,
        help=(
            "Max concurrent activities"
            f" (default: {DEFAULT_MAX_CONCURRENT_ACTIVITIES})"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    asyncio.run(run_worker(args.temporal_host, args.max_concurrent_activities))


if __name__ == "__main__":
    main()
