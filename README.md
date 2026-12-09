# nedogodot

A Godot 4.7 GDExtension (C++, [godot-cpp](https://github.com/godotengine/godot-cpp) 10.0.0) that brings
the **Neural Deformable Optimizer** ([NeDO](https://zhoujingyu.com/nedo/), [code](https://github.com/zhojyu/nedo))
to Godot. The goals are self-colliding, multi-layer cloth and volumetric soft bodies with no
interpenetration, beyond what Godot's built-in `SoftBody3D` can do.

**Status:** Phase 1 (CPU solver and `NedoCloth3D` node) complete. Phase 2 (GPU port) complete: the whole step runs on the GPU (`NedoCloth3D.backend`), a 3K-vertex sheet at 60 fps. Phase 3 (volumetric soft bodies) in progress: `NedoSoftBody3D` runs on the CPU. See [docs/PLAN.md](docs/PLAN.md) for the roadmap and testing strategy, and [docs/user-notes.md](docs/user-notes.md) for practical notes on using the addon (performance and settings).

## Setup

```sh
git submodule update --init                       # godot-cpp, thirdparty/nedo (reference)
python -m venv .venv
.venv/Scripts/python -m pip install -r tools/requirements.txt   # (bin/ instead of Scripts/ on Linux/macOS)
```

On Windows, you need Visual Studio with the "Desktop development with C++" workload. It also
provides clang-format and clang-tidy. Godot 4.7 must be on `PATH` as `godot` (or set `GODOT=...`).

## Build and test

```sh
python -m SCons                     # extension → project/addons/nedogodot/bin/
python -m SCons tests               # native core tests → bin/nedo_tests
python tools/check.py               # the full quality gate (format, build, tidy, tests, lint)
python tools/check.py --fix         # apply formatters
python tools/check.py --skip tidy   # quicker local loop (--skip gpu on machines without a GPU)
```

Manual test rigs: open `project/` in Godot and press F5. Each phase's checklist is in
[docs/manual-tests/](docs/manual-tests/).

## Layout

| Path | Contents |
|------|----------|
| `src/core/` | Pure C++17 simulation core (no Godot dependency). The CPU reference. |
| `src/godot/` | GDExtension bindings. |
| `src/gpu/` | Compute shaders (`shaders/*.glsl`, embedded at build time) and the `RenderingDevice` layer. |
| `tests/core/`, `tests/fixtures/` | doctest unit and golden tests, plus golden data generated from upstream. |
| `project/addons/nedogodot/` | The shippable addon: `.gdextension`, binaries, network weights. |
| `project/rigs/`, `project/tests/` | Manual test rigs, headless GDScript integration tests. |
| `tools/check.py` | Quality gate. The `gpu` step opens a small window (GPU tests need a `RenderingDevice`). |
| `tools/build/` | Build helpers (shader embedding). |
| `tools/reference/` | Weight conversion and golden-fixture generation from upstream (Python, CPU). |
| `thirdparty/` | doctest (vendored), upstream NeDO (submodule, pinned). |

## Regenerating weights and fixtures

```sh
.venv/Scripts/python tools/reference/convert_weights.py   # checkpoint → .nedow (safe weights-only load)
.venv/Scripts/python tools/reference/make_fixtures.py     # tests/fixtures/*.nta from upstream code
```

## License

Apache-2.0 for the NeDO-derived code; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
