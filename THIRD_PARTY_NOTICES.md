# Third-party notices

## NeDO: Neural Deformable Optimizer

- Source: <https://github.com/zhojyu/nedo> (pinned as `thirdparty/nedo`, commit `df8f894`)
- Copyright: Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen
- License: Apache License 2.0
- Used for: the algorithms ported in `src/core/` (network, energies, contact, DAT) and the
  pretrained weights converted to `project/addons/nedogodot/weights/nedo_2026-12-05.nedow`.
- The pretrained checkpoint was trained on data from HOOD, ContourCraft and VTO-Dataset.
  Review those datasets' terms before any commercial distribution of the weights.

## Newton (DAT collision code, via NeDO)

- Source: <https://github.com/newton-physics/newton>
- Copyright: The Newton Developers
- License: Apache License 2.0

## godot-cpp

- Source: <https://github.com/godotengine/godot-cpp> (submodule, 10.0.0-stable)
- License: MIT

## doctest

- Source: <https://github.com/doctest/doctest> v2.4.12 (vendored in `thirdparty/doctest/`)
- License: MIT (see `thirdparty/doctest/LICENSE.txt`)
