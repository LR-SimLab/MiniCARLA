# External inputs

The self-contained [quick start](../README.md) does not access GitHub,
CARLA or Epic services at runtime. These notes describe optional integrations.
Use local copies you are authorized to access and retain their original terms.

| Component | Local input expected by the adapters |
| --- | --- |
| [CARLA 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15) | Matching client and server. The source adapter looks under `.sources/carla/PythonAPI/carla`. The Win64 dependency verifier looks under `.sources/server/WindowsNoEditor` |
| [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) | Matching scenario runner, leaderboard, route XML, generated route plan and scenario metadata. The client worker searches `.sources/Bench2Drive` |
| Vehicle and map inputs | Locally generated vehicle catalog, dimensions, map cache, weather manifest and scenario inputs. The loader validates pinned digests. An arbitrary map with the same route ID is insufficient |
| Serverless physics | Compatible native modules plus derived geometry and scene configuration. These are separate from the observation extension |

## Optional UE dependency check

The original Win64 setup uses a pinned CARLA fork of UE 4.26. Check your
[Epic GitHub access](https://www.unrealengine.com/en-US/ue-on-github) first.
The dependency tool needs Git access to that fork and a matching local CARLA
distribution. It does not grant access, build UE or package a simulator.

In a fresh working directory, with the server files in place, the following
command requests the pinned sparse checkout using your own Git credentials.
It also fetches missing import libraries from the upstream manifest and
verifies the local runtime libraries. If you have an existing checkout at
`.sources/ue4-carla-physics`, use the verification-only mode below to avoid
changing its revision or sparse checkout.

```sh
python tools/ue_physics.py --checkout --fetch
```

To verify an already provisioned checkout and dependencies without fetching,
run `python tools/ue_physics.py`. The tool writes a local report in
`logs/mkz-original/`. A successful check verifies these inputs only.

## Before sharing a change

Stage only the intended source files and run `python tools/release_audit.py`.
Review the actual staged diff as well. The scanner checks the current Git
index for common mistakes. It cannot establish ownership or inspect the
history of a repository.
