"""Check Python, packages, Java, Hadoop Streaming, and packaged data files.

Works on macOS, Linux, and Windows using only the Python standard library.
Exit code is 0 when all required checks pass, or 1 when any required check fails.
"""
import argparse
import importlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_MODULES = (
    ("numpy", "numpy==2.3.5"),
    ("PIL", "pillow==13.0.0"),
    ("reportlab", "reportlab==4.4.9"),
)
REQUIRED_DATA = (
    ("triplets_file.csv", "triplets_file.csv.gz"),
    ("unique_tracks.txt", "unique_tracks.txt.gz"),
    ("sid_mismatches.txt", "sid_mismatches.txt.gz"),
    ("id_lists_lastfm.tar.gz",),
)


def check_python():
    ok = (3, 11) <= sys.version_info[:2] <= (3, 14)
    version = platform.python_version()
    if ok:
        return True, f"Python {version} ({sys.executable})"
    return False, f"Python {version} found; requirements.txt needs Python 3.11-3.14"


def check_modules():
    results = []
    for module_name, requirement in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            results.append((True, f"{requirement} -> {module_name} {version}"))
        except ImportError:
            results.append((False, f"Missing {requirement} (run: python -m pip install -r requirements.txt)"))
    return results


def check_data(data_dir):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return [(False, f"Data directory not found: {data_dir}")]
    results = []
    for alternatives in REQUIRED_DATA:
        found = [name for name in alternatives if (data_dir / name).is_file()]
        if found:
            results.append((True, f"Data file: {found[0]}"))
        else:
            joined = " or ".join(alternatives)
            results.append((False, f"Missing data file: {data_dir / joined}"))
    return results


def check_java():
    java_home = os.environ.get("JAVA_HOME")
    exe_name = "java.exe" if os.name == "nt" else "java"
    java_bin = str(Path(java_home) / "bin" / exe_name) if java_home else shutil.which("java")
    if not java_bin or not Path(java_bin).is_file():
        return False, "Java not found. Set JAVA_HOME to a JDK 11 installation (e.g. source .local/hadoop-env.sh)."
    completed = subprocess.run([java_bin, "-version"], capture_output=True, text=True)
    output = (completed.stderr or completed.stdout).strip().splitlines()
    summary = output[0] if output else "unknown version"
    if completed.returncode != 0:
        return False, f"java -version failed ({java_bin}): {summary}"
    note = "" if java_home else " (JAVA_HOME is unset; setting it explicitly is recommended)"
    if "11." not in summary and '"11' not in summary:
        note += " (note: project baseline uses JDK 11)"
    return True, f"Java: {summary} [{java_bin}]{note}"


def check_hadoop():
    from hadoop_similarity import RUNTIME_CONFIG, find_hadoop_streaming

    if os.name == "nt" and RUNTIME_CONFIG.is_file():
        return True, f"Windows WSL Hadoop config found: {RUNTIME_CONFIG}"

    hadoop_bin, streaming_jar = find_hadoop_streaming()
    if not hadoop_bin:
        if os.name == "nt":
            return False, (
                "Hadoop CLI not found. On Windows, run "
                "`python scripts/setup_hadoop_wsl.py --distribution Ubuntu` (see README.md)."
            )
        return False, (
            "Hadoop CLI not found. Run `python3 scripts/setup_hadoop_unix.py` and "
            "`source .local/hadoop-env.sh`, or set HADOOP_HOME."
        )
    if not streaming_jar:
        hint = ""
        if platform.system() == "Darwin" and "homebrew" in hadoop_bin.lower():
            hint = " (On Homebrew macOS, set HADOOP_HOME=$(brew --prefix hadoop)/libexec.)"
        return False, (
            f"Hadoop CLI found ({hadoop_bin}), but hadoop-streaming-*.jar was not discovered.{hint} "
            "Set HADOOP_HOME or HADOOP_STREAMING_JAR."
        )
    completed = subprocess.run([hadoop_bin, "version"], capture_output=True, text=True)
    if completed.returncode != 0 or not completed.stdout.strip():
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        msg = detail[-1] if detail else "unknown error"
        return False, f"`{hadoop_bin} version` failed: {msg}"
    version_line = completed.stdout.splitlines()[0]
    return True, f"Hadoop: {version_line} [{hadoop_bin}] with {streaming_jar}"


def path_warnings():
    warnings = []
    if any(ch.isspace() for ch in str(ROOT)):
        warnings.append(
            f"Repository path contains spaces ({ROOT}); Hadoop Streaming may fail if sys.executable "
            "or script paths contain spaces."
        )
    if any(ch.isspace() for ch in sys.executable):
        warnings.append(
            f"Python executable path contains spaces ({sys.executable}); consider creating .venv in a path without spaces."
        )
    return warnings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Directory containing the 4 input datasets.")
    args = parser.parse_args(argv)

    checks = []
    checks.append(check_python())
    checks.extend(check_modules())
    checks.extend(check_data(args.data_dir))
    if os.name != "nt":
        checks.append(check_java())
    checks.append(check_hadoop())

    failed = 0
    for ok, message in checks:
        label = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"[{label}] {message}")

    for warning in path_warnings():
        print(f"[WARN] {warning}")

    if failed:
        guide = "README.md" if os.name == "nt" else "docs/macos-linux-setup.md"
        print(f"\n{failed} check(s) failed. See {guide} for setup instructions.")
        return 1
    print("\nAll environment checks passed.")
    print("Optional live Hadoop smoke test: python hadoop_similarity.py --verify")
    return 0


if __name__ == "__main__":
    sys.exit(main())
