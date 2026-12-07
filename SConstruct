#!/usr/bin/env python
"""Build script for the nedogodot GDExtension.

Targets:
    scons                       build the extension (default)
    scons tests                 build the native core test runner (bin/nedo_tests)
    scons compiledb=yes         also write compile_commands.json (for clang-tidy / IDEs)
Common options (from godot-cpp): target=template_debug|template_release, dev_build=yes, ...
"""

import os
import sys
from pathlib import Path

env = SConscript("godot-cpp/SConstruct", {"api_version": "4.7"})

ROOT = Dir("#").abspath
ADDON_BIN = "project/addons/nedogodot/bin"
LIB_NAME = "libnedogodot"
IS_MSVC = env.get("is_msvc", False)

core_sources = sorted(Glob("src/core/*.cpp", strings=True))
godot_sources = sorted(Glob("src/godot/*.cpp", strings=True))
gpu_sources = sorted(Glob("src/gpu/*.cpp", strings=True))
test_sources = sorted(Glob("tests/core/*.cpp", strings=True))


def strict(e):
    """Strict warnings for our own code. Angle-bracket (third-party) headers are excluded."""
    if IS_MSVC:
        e.Append(CCFLAGS=["/W4", "/WX", "/permissive-", "/external:anglebrackets", "/external:W0"])
    else:
        e.Append(CCFLAGS=["-Wall", "-Wextra", "-Wpedantic", "-Werror", "-Wshadow", "-Wconversion"])
    return e


# --- Embedded compute shaders ----------------------------------------------------------------
sys.path.insert(0, os.path.join(ROOT, "tools", "build"))
import embed_shaders  # noqa: E402


def build_shader_header(target, source, env):
    kernels = [os.path.abspath(str(s)) for s in source if os.path.dirname(os.path.abspath(str(s))).endswith("shaders")]
    include_dir = os.path.join(ROOT, "src", "gpu", "shaders", "include")
    try:
        embed_shaders.write(Path(str(target[0])), [Path(k) for k in kernels], Path(include_dir))
    except embed_shaders.EmbedError as error:
        print(f"error: {error}")
        return 1
    return None


shader_header = env.Command(
    "build/gen/nedo_shaders.gen.h",
    sorted(Glob("src/gpu/shaders/*.glsl", strings=True))
    + sorted(Glob("src/gpu/shaders/include/*.glsl", strings=True))
    + ["tools/build/embed_shaders.py"],
    Action(build_shader_header, "Embedding compute shaders -> $TARGET"),
)

# --- Extension -------------------------------------------------------------------------------
ext_env = strict(env.Clone())
ext_env.Append(CPPPATH=["src/core", "src/godot", "src/gpu", "#build/gen"])
ext_objects = [
    ext_env.SharedObject(f"build/ext/{os.path.splitext(s)[0]}", s) for s in core_sources + godot_sources + gpu_sources
]
ext_env.Depends(ext_objects, shader_header)

if env["platform"] == "macos":
    library = ext_env.SharedLibrary(
        "{0}/{1}.{2}.{3}.framework/{1}.{2}.{3}".format(ADDON_BIN, LIB_NAME, env["platform"], env["target"]),
        source=ext_objects,
    )
else:
    library = ext_env.SharedLibrary(
        "{}/{}{}{}".format(ADDON_BIN, LIB_NAME, env["suffix"], env["SHLIBSUFFIX"]),
        source=ext_objects,
    )
env.NoCache(library)
Default(library)

# --- Native tests (no Godot dependency; exceptions enabled for doctest) ------------------------
test_env = strict(env.Clone())
if IS_MSVC:
    defines = [d for d in test_env["CPPDEFINES"] if not (isinstance(d, (tuple, list)) and d[0] == "_HAS_EXCEPTIONS")]
    test_env.Replace(CPPDEFINES=defines)
    test_env.Append(CXXFLAGS=["/EHsc"])
else:
    test_env.Append(CXXFLAGS=["-fexceptions"])
fixture_dir = os.path.join(ROOT, "tests", "fixtures").replace("\\", "/")
weights_path = os.path.join(ROOT, ADDON_BIN, "..", "weights", "nedo_2026-12-05.nedow").replace("\\", "/")
test_env.Append(
    CPPPATH=["src/core", "#thirdparty/doctest", "tests/core"],
    CPPDEFINES=[("NEDO_FIXTURE_DIR", f'\\"{fixture_dir}\\"'), ("NEDO_WEIGHTS_PATH", f'\\"{weights_path}\\"')],
)
test_env.Replace(LIBS=[])
test_objects = [
    test_env.Object(f"build/tests/{os.path.splitext(s)[0]}", s) for s in core_sources + test_sources
]
tests = test_env.Program("bin/nedo_tests", test_objects)
env.Alias("tests", tests)
