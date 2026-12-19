"""Quality gate for nedogodot. Run from anywhere:  python tools/check.py [--fix] [--skip STEP ...]

Steps (in order): format, build, tidy, unit, godot, gpu, ruff, gdscript.
  (gpu opens a small window: GPU tests need a RenderingDevice, which --headless lacks.)
  --fix        apply clang-format / ruff --fix / gdformat instead of only checking
  --skip NAME  skip a step (repeatable), e.g. --skip tidy for a quick local loop
Exit code is non-zero if any step fails. Uses the repo's .venv when present.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV_SCRIPTS = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
CPP_DIRS = ("src", "tests/core")
STEPS = ("format", "build", "tidy", "unit", "godot", "gpu", "ruff", "gdscript")
# Godot reports leaks and script errors on stderr/stdout but still exits 0; treat them as failures.
GODOT_FAILURE_MARKERS = ("ObjectDB instance was leaked", "SCRIPT ERROR:", "ERROR: ")
# Errors that tests trigger on purpose (error-path tests).
GODOT_EXPECTED_ERRORS = (
    "NedoCloth3D: cloth model: non-manifold edge",
    "NedoCloth3D: rest_from_uv needs a cloth_mesh with UVs",
    "NedoSoftBody3D.set_attachments: vertices and targets differ in size",
    "NedoCloth3D.attach_to: expected a NedoSkinnedCollider3D in the scene tree",
    "NedoCloth3D.attach_to: vertex index out of range",
    "NedoCloth3D.attach_to: no vertices given, and none has a green vertex colour",
    "NedoDeformable3D.simulate_bodies: not a NedoDeformable3D",
)


def find_tool(name: str) -> str | None:
    for candidate in (VENV_SCRIPTS / name, VENV_SCRIPTS / f"{name}.exe"):
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":  # Visual Studio ships clang-format / clang-tidy
        vswhere = Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft Visual Studio/Installer/vswhere.exe"
        if vswhere.exists():
            install = subprocess.run(
                [str(vswhere), "-latest", "-property", "installationPath"], capture_output=True, text=True
            ).stdout.strip()
            llvm = Path(install) / "VC/Tools/Llvm/x64/bin" / f"{name}.exe"
            if llvm.exists():
                return str(llvm)
    return None


def find_godot() -> str | None:
    env = os.environ.get("GODOT")
    if env and Path(env).exists():
        return env
    for name in ("godot", "godot4"):
        found = shutil.which(name)
        if found:
            return found
    return None


def cpp_files() -> list[str]:
    files = []
    for directory in CPP_DIRS:
        files += [str(p) for p in (ROOT / directory).rglob("*") if p.suffix in (".cpp", ".h")]
    return sorted(files)


def run(cmd: list[str], **kwargs) -> bool:
    print("  $", " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))[:200], flush=True)
    return subprocess.run(cmd, cwd=ROOT, **kwargs).returncode == 0


def python() -> str:
    exe = VENV_SCRIPTS / ("python.exe" if os.name == "nt" else "python")
    return str(exe) if exe.exists() else sys.executable


# ---------------------------------------------------------------------------------------------


def step_format(fix: bool) -> bool:
    tool = find_tool("clang-format")
    if not tool:
        print("  clang-format not found")
        return False
    args = ["-i"] if fix else ["--dry-run", "--Werror"]
    return run([tool, *args, *cpp_files()])


def step_build(fix: bool) -> bool:
    jobs = str(os.cpu_count() or 4)
    return run([python(), "-m", "SCons", f"-j{jobs}", "compiledb=yes", ".", "tests"])


def step_tidy(fix: bool) -> bool:
    tool = find_tool("clang-tidy")
    if not tool:
        print("  clang-tidy not found")
        return False
    if not (ROOT / "compile_commands.json").exists():
        print("  compile_commands.json missing (run the build step)")
        return False
    sources = [str(p) for p in sorted((ROOT / "src" / "core").glob("*.cpp"))]
    # MSVC-only flags in compile_commands.json are irrelevant to clang-tidy.
    extra = ["--extra-arg=-Wno-unused-command-line-argument"]
    return run([tool, "-p", str(ROOT), "--quiet", *extra, *(["--fix"] if fix else []), *sources])


def step_unit(fix: bool) -> bool:
    exe = ROOT / "bin" / ("nedo_tests.exe" if os.name == "nt" else "nedo_tests")
    return run([str(exe), "--no-intro"])


def step_godot(fix: bool) -> bool:
    godot = find_godot()
    if not godot:
        print("  Godot not found (set GODOT=path/to/godot)")
        return False
    project = str(ROOT / "project")
    # Import first so newly added scripts/classes are registered, then run the test runner.
    if not run([godot, "--headless", "--path", project, "--import"], capture_output=True):
        return False
    return run_godot_tests([godot, "--headless", "--path", project, "-s", "res://tests/run_tests.gd"])


def step_gpu(fix: bool) -> bool:
    godot = find_godot()
    if not godot:
        print("  Godot not found (set GODOT=path/to/godot)")
        return False
    project = str(ROOT / "project")
    cmd = [godot, "--path", project, "--resolution", "320x180", "-s", "res://tests/run_tests.gd"]
    return run_godot_tests([*cmd, "--", "--dir=res://tests/gpu"])


def run_godot_tests(cmd: list[str]) -> bool:
    """Run a Godot test command, echo its output, and fail on errors or leaks even if it exits 0."""
    print("  $", " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))[:200], flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = proc.stdout + proc.stderr
    for line in output.splitlines():
        expected = any(e in line for e in GODOT_EXPECTED_ERRORS)
        print(f"{line}   <- expected: an error-path test triggers this" if expected else line)
    sys.stdout.flush()
    problems = [
        line
        for line in output.splitlines()
        if any(m in line for m in GODOT_FAILURE_MARKERS) and not any(e in line for e in GODOT_EXPECTED_ERRORS)
    ]
    for line in problems:
        print(f"  !! {line}")
    return proc.returncode == 0 and not problems


def step_ruff(fix: bool) -> bool:
    tool = find_tool("ruff")
    if not tool:
        print("  ruff not found")
        return False
    ok = run([tool, "check", *(["--fix"] if fix else []), "tools"])
    return run([tool, "format", *([] if fix else ["--check"]), "tools"]) and ok


def step_gdscript(fix: bool) -> bool:
    lint, fmt = find_tool("gdlint"), find_tool("gdformat")
    if not lint or not fmt:
        print("  gdtoolkit not found")
        return False
    scripts = [str(p) for p in (ROOT / "project").rglob("*.gd") if ".godot" not in p.parts and "addons" not in p.parts]
    if not scripts:
        return True
    ok = run([fmt, *([] if fix else ["--check"]), *scripts])
    return run([lint, *scripts]) and ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fix", action="store_true")
    parser.add_argument("--skip", action="append", default=[], choices=STEPS)
    args = parser.parse_args()

    results = {}
    for name in STEPS:
        if name in args.skip:
            results[name] = "skipped"
            continue
        print(f"== {name}", flush=True)
        start = time.perf_counter()
        ok = globals()[f"step_{name}"](args.fix)
        results[name] = f"{'ok' if ok else 'FAILED'} ({time.perf_counter() - start:.1f}s)"
    print("\nSummary")
    for name, result in results.items():
        print(f"  {name:9s} {result}")
    return 0 if all(not r.startswith("FAILED") for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
