# Legacy CARLA setup

These notes document the original CARLA utilities. The final steering study used [MetaDrive](metadrive_setup.md).

Official CARLA server packages support Windows 10/11 and Ubuntu 20.04/22.04.
The 0.9.16 PyPI client wheels actually published are for x86-64 Windows/Linux,
Python 3.10, 3.11 and 3.12. Use **Python 3.10** for this project.
Neither the server nor the official client wheel is available for macOS/Apple
Silicon. A Mac therefore cannot run these simulator commands as a remote client
using the official wheel; execute them on the supported host.

The official recommendation is a dedicated GPU equivalent to an NVIDIA RTX 2070
or better with at least 8 GB VRAM, and approximately 20 GB simulator disk space.
Allow extra space for unpacking, recordings, datasets and checkpoints. These are
recommendations, not a guarantee of performance. The available ThinkPad has
integrated Intel Graphics; it is not our CARLA simulator host.

### Mac development (no simulator or ML dependencies)

```sh
/opt/homebrew/bin/python3.10 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,data]"
.venv/bin/neurodrive-doctor
.venv/bin/python -m pytest
.venv/bin/ruff check .
```

`requirements.txt` is an alternative development install:
`python -m pip install -r requirements.txt` in the selected virtual environment.
Do not install the `simulator` extra on macOS; pip has no matching official wheel.

### Windows simulator host (PowerShell)

Before downloading CARLA, collect hardware information:

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, OSArchitecture
Get-CimInstance Win32_ComputerSystem | Select-Object Model, TotalPhysicalMemory
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Get-PSDrive -PSProvider FileSystem
py -0p
```

Also inspect **Task Manager > Performance > GPU > Dedicated GPU memory** and share
the GPU model, dedicated VRAM and RAM. Do not equate shared graphics memory with
dedicated VRAM. CIM's AdapterRAM field can misreport modern GPUs, so it is not used.
The commands above inspect the Windows host, not this Mac.

After confirming adequate hardware, install 64-bit Python 3.10 and download/extract
the **0.9.16 Windows UE4 package** from the official release below, outside this repo.
From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[simulator,dev]"
.\.venv\Scripts\neurodrive-doctor.exe
```

In another terminal, launch `CarlaUE4.exe` from its extracted directory. Do not
enable no-rendering mode: RGB cameras need rendering. Start with the packaged
default map; the smoke test does not load or assume Town01.

```powershell
.\.venv\Scripts\neurodrive-smoke.exe
.\.venv\Scripts\neurodrive-camera-demo.exe --exclusive-server --config config/simulator.json --output results/smoke-001
```

Equivalent script entry points are
`python scripts/carla_smoke_test.py` and
`python scripts/camera_drive.py --exclusive-server --config config/simulator.json --output results/smoke-001`.
Run them after installing the package. For a supported Ubuntu x86-64 host, create
the same Python 3.10 environment, install the same extra, launch `./CarlaUE4.sh`,
and use `.venv/bin/neurodrive-smoke` / `.venv/bin/neurodrive-camera-demo`.

Client and server must both report exactly `0.9.16`. The versioned quick-start
page still contains old 0.9.15 examples; use the explicit **0.9.16 release**, not
those stale example download/wheel names.

## What the tests do

- `neurodrive-doctor`: read-only OS/Python/disk/package report; wheel support is
  not proof that GPU hardware is sufficient.
- `neurodrive-smoke`: connects, checks both versions, reports map/frame. It does
  not tick, load maps, spawn actors or change world settings.
- `neurodrive-camera-demo`: requires a **dedicated server** with no other ticking
  clients, expert agents or Traffic Manager. It refuses an already-synchronous
  world and no-rendering mode. It changes global world settings temporarily.
- The demo spawns a vehicle and RGB camera, uses a 0.1-second fixed timestep with
  compatible physics substeps, brakes for 5 ticks, applies scripted throttle/
  steering for 20 ticks, then brakes for 5 ticks. This is **not autonomous driving**.
- Every image must match the tick frame, snapshot timestamp, configured dimensions
  and BGRA buffer size. PNGs, frame/control JSONL and run metadata are saved to a
  **new** output directory. Success is written only after cleanup finishes.
- On normal completion, runtime error or Ctrl-C, cleanup attempts to stop/destroy
  the camera, brake/destroy the vehicle and restore original world settings.
  Cleanup errors produce failure, not success. Hard process termination, a network
  loss or a crashed server can prevent cleanup; restart that dedicated server.

The demo has no route following, obstacle avoidance, collision/off-road scoring or
speed regulation. Inspect the spawn area before running; use a different
`spawn_index` in a copied config if occupied. Keep this bounded test in an empty
simulation. Its images are **not an expert training dataset**; the record associates
the control applied before a tick with the observation after that tick. A future
behavioral-cloning collector must explicitly implement observation-to-next-action
timing instead of reusing these labels.

Do not expose CARLA ports publicly. For a trusted private network, `--host`,
`--port` and `--timeout` are available; the default ports are 2000 and 2001.
Use a unique output directory for each run. Generated data, results and model
checkpoints are ignored by Git.

## Verified installation references

- [Official 0.9.16 quick start](https://carla.readthedocs.io/en/0.9.16/start_quickstart/)
- [Official 0.9.16 release / UE4 packages](https://github.com/carla-simulator/carla/releases/tag/0.9.16)
- [Published 0.9.16 client wheels](https://pypi.org/project/carla/0.9.16/#files)
- [Synchronous mode, camera delay and physics substeps](https://carla.readthedocs.io/en/0.9.16/adv_synchrony_timestep/)
- [0.9.16 Python API](https://carla.readthedocs.io/en/0.9.16/python_api/)
