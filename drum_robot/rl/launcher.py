"""Run train.py as several processes that train one policy, on one GPU or more.

Each process has its own environments (other scores and actions per process) and its own
PPO; RSL-RL averages their gradients at every update (runner.py), so they keep the same
policy and learn as one run with all the environments together.

The processes of a GPU share it through a CUDA MPS daemon, started here for that GPU only
and stopped at the end: without it they would take turns on the GPU and be slower than
one process. The first process writes the run (curves, policies; its curves are those of
its own environments); the output of the others is in process_<n>.log of the run.

Measured 2026-12-15 on two RTX 4090: 2 processes of 2048 environments per GPU take 16 GB
of each and collect 3 times what one process does; 3 of 2048 do not fit in 24 GB.
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

STOP_WAIT_S = 60  # the others get this long to end after the first process has


def launch(script: str, script_args: list[str], gpus: list[int], processes: int, log_dir: str) -> int:
    """Start `processes` copies of `script` on each GPU of `gpus` (as nvidia-smi numbers
    them) and wait for them. Each gets script_args, --device cuda:0 (the daemon shows a
    process its GPU only) and --log_dir. Returns 0 if all ended well."""
    os.makedirs(log_dir)
    work_dir = tempfile.mkdtemp(prefix="drum_mps_")
    with socket.socket() as probe:  # a free port for the processes to find each other
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    world = len(gpus) * processes
    daemons, started = [], []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that a kill also goes through `finally`
    try:
        for gpu in gpus:
            uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(gpu)],
                                  capture_output=True, text=True, check=True).stdout.strip()
            # A daemon of our own: only processes given this pipe folder use it. It sees its
            # GPU only, so its clients name the GPU by UUID and find it as cuda:0.
            gpu_env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=os.path.join(work_dir, f"pipe{gpu}"),
                           CUDA_MPS_LOG_DIRECTORY=os.path.join(work_dir, f"log{gpu}"))
            os.makedirs(gpu_env["CUDA_MPS_PIPE_DIRECTORY"])
            os.makedirs(gpu_env["CUDA_MPS_LOG_DIRECTORY"])
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env=dict(gpu_env, CUDA_VISIBLE_DEVICES=str(gpu)), check=True)
            daemons.append(gpu_env)
            for _ in range(processes):
                rank = len(started)
                env = dict(gpu_env, CUDA_VISIBLE_DEVICES=uuid, WORLD_SIZE=str(world), RANK=str(rank),
                           MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), OMNI_KIT_ACCEPT_EULA="YES")
                command = [sys.executable, "-u", script, *script_args, "--device", "cuda:0", "--log_dir", log_dir]
                output = None if rank == 0 else open(os.path.join(log_dir, f"process_{rank}.log"), "w")
                started.append(subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True))
        print(f"[launcher] {world} processes on GPU {gpus}, logs: {log_dir}", flush=True)

        first_done = None
        while True:
            codes = [process.poll() for process in started]
            failed = [rank for rank, code in enumerate(codes) if code not in (None, 0)]
            if failed:
                print(f"[launcher] process {failed[0]} ended with code {codes[failed[0]]}"
                      + (f"; see {os.path.join(log_dir, f'process_{failed[0]}.log')}" if failed[0] else ""), flush=True)
                return 1
            if all(code == 0 for code in codes):
                return 0
            if codes[0] == 0:
                first_done = first_done or time.time()
                if time.time() - first_done > STOP_WAIT_S:
                    return 0
            time.sleep(1.0)
    finally:
        for process in started:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for process in started:
            process.wait()
        for gpu_env in daemons:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=gpu_env, timeout=30, capture_output=True)
        shutil.rmtree(work_dir, ignore_errors=True)
