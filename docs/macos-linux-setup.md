# Building and running on macOS and Linux

This guide explains how to set up Python, Java 11, and Apache Hadoop Streaming 3.4.2 natively on macOS or Linux without WSL. All analysis code (`reproduce.py`, `webui.py`, `hadoop_similarity.py`, `recommender.py`, `auth.py`, `figures.py`) is pure Python and works natively on POSIX platforms once `JAVA_HOME` and `HADOOP_HOME` are configured.

> **Important:** The project does not use `.local/hadoop-runtime.json` on macOS or Linux (`hadoop_similarity.py` reads that file only on Windows). On macOS and Linux, Hadoop is discovered from `HADOOP_HOME` (or `PATH`) and `HADOOP_STREAMING_JAR`.

## Prerequisites

| Requirement | Supported versions | Notes |
| --- | --- | --- |
| Operating system & CPU | macOS (`arm64` Apple Silicon, `x86_64` Intel) or Linux (`x86_64`, `aarch64`/`arm64`) | Native execution (no WSL or Docker required) |
| Python | **3.11–3.14** | Required by `numpy==2.3.5` and `pillow==13.0.0` (`reportlab==4.4.9` requires 3.10–3.x) |
| Java | **JDK 11** (Eclipse Temurin 11 recommended) | Matches the project's baseline; newer JDKs may log module-access warnings or require extra flags with Hadoop 3.4.2 |
| Apache Hadoop | **3.4.2** (standalone mode with Streaming JAR) | Needs `bin/hadoop` and `share/hadoop/tools/lib/hadoop-streaming-3.4.2.jar` |
| Utilities | `tar` | Used by `scripts/setup_hadoop_unix.py` to preserve POSIX permissions and symlinks |

### Path guidance

Keep the repository and your Python virtual environment (`.venv/`) in a directory path **without spaces**. `hadoop_similarity.py` passes the mapper and reducer commands via `shlex.join([sys.executable, script.name, ...])` to Hadoop Streaming, and spaces in `sys.executable` can cause job launch issues.

## Option 1 (recommended): Project-local setup script

`scripts/setup_hadoop_unix.py` mirrors the Windows WSL installer (`scripts/setup_hadoop_wsl.py`). It requires no administrator privileges and does not modify system Java or Hadoop settings.

From the repository root:

```sh
python3 scripts/setup_hadoop_unix.py
source .local/hadoop-env.sh
```

What the script does:

1. Detects your OS and CPU architecture (`mac`/`linux` and `aarch64`/`x64`). On Apple Silicon running an x86_64 Rosetta Python, pass `--arch aarch64` to fetch the native ARM64 JDK.
2. Downloads Apache Hadoop `3.4.2` from `downloads.apache.org` (falling back to `archive.apache.org` if the release has been archived) and verifies its SHA-512 checksum.
3. Extracts only the runtime components needed for standalone Hadoop Streaming into `.local/runtime/hadoop-3.4.2/` (skipping the large HTML documentation tree).
4. Downloads the matching Eclipse Temurin JDK 11 archive, verifies its SHA-256 checksum, and extracts it to `.local/runtime/java/`. (On macOS, `JAVA_HOME` automatically resolves to `.local/runtime/java/Contents/Home`.)
5. Writes `.local/hadoop-env.sh` exporting `JAVA_HOME`, `HADOOP_HOME`, `HADOOP_STREAMING_JAR`, and `PATH`.
6. Verifies the runtime by executing `hadoop version`.

Re-run `source .local/hadoop-env.sh` in every new terminal session before running `reproduce.py`, `webui.py`, or `hadoop_similarity.py`.

Cached archives under `.local/runtime/` are verified and reused on repeat runs. The `.local/` directory is gitignored.

### Reusing an existing JDK 11

If you already have JDK 11 installed:

```sh
python3 scripts/setup_hadoop_unix.py --java-home /path/to/jdk-11
# or, when JAVA_HOME is already exported:
python3 scripts/setup_hadoop_unix.py --skip-java
```

## Option 2: System or package-manager installation

If you prefer managing Java and Hadoop outside `.local/runtime/`, copy [scripts/hadoop-env.sh.example](../scripts/hadoop-env.sh.example) to `.local/hadoop-env.sh`, edit the paths, and run `source .local/hadoop-env.sh`.

### macOS (Homebrew)

1. Install Python 3.12 (or any 3.11–3.14), OpenJDK 11, and Hadoop:

   ```sh
   brew install python@3.12 openjdk@11 hadoop
   ```

2. Point `JAVA_HOME` and `HADOOP_HOME` at Homebrew's paths (works on both Apple Silicon `/opt/homebrew` and Intel `/usr/local`):

   ```sh
   export JAVA_HOME="$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home"
   export HADOOP_HOME="$(brew --prefix hadoop)/libexec"
   export HADOOP_STREAMING_JAR="$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar | head -n 1)"
   export PATH="$HADOOP_HOME/bin:$PATH"
   ```

   > **Important Homebrew layout note:** Always set `HADOOP_HOME` to `$(brew --prefix hadoop)/libexec`, **not** `$(brew --prefix hadoop)`. `hadoop_similarity.py` looks for both `$HADOOP_HOME/bin/hadoop` and `$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-*.jar`, which live under `libexec/`.

   If you install Eclipse Temurin 11 via cask instead (`brew install --cask temurin@11`), set `JAVA_HOME` with:

   ```sh
   export JAVA_HOME="$(/usr/libexec/java_home -v 11)"
   ```

### Linux (Debian/Ubuntu, Fedora/RHEL, Arch)

1. Install Python 3.11+, `venv`/`pip`, and optionally serif fonts for report JPEG figures (`figures.py` falls back cleanly to Pillow's default font if these are absent):

   - **Debian/Ubuntu:**
     ```sh
     sudo apt update
     sudo apt install -y python3 python3-venv python3-pip tar fonts-liberation fonts-dejavu-core
     ```
   - **Fedora/RHEL:**
     ```sh
     sudo dnf install -y python3 python3-pip tar liberation-serif-fonts dejavu-serif-fonts
     ```
   - **Arch Linux:**
     ```sh
     sudo pacman -S --needed python tar ttf-liberation ttf-dejavu
     ```

   Confirm `python3 --version` is 3.11–3.14. If your distribution ships an older Python (e.g., Ubuntu 20.04/22.04 with Python 3.8/3.10), install Python 3.12 via your distro's toolchain, `pyenv`, or Conda before creating the virtual environment.

2. Install Java 11 and Apache Hadoop 3.4.2 using **Option 1** (`python3 scripts/setup_hadoop_unix.py`), or install JDK 11 via your package manager and extract Apache Hadoop manually:

   - **Debian/Ubuntu JDK 11:**
     ```sh
     sudo apt install -y openjdk-11-jdk
     export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64   # use arm64 on ARM64
     ```
   - **Manual Apache Hadoop 3.4.2:**
     ```sh
     export HADOOP_HOME=/opt/hadoop-3.4.2
     export HADOOP_STREAMING_JAR="$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.4.2.jar"
     export PATH="$HADOOP_HOME/bin:$PATH"
     ```
     (Use `python3 scripts/setup_hadoop_unix.py --skip-java` instead if you want automatic download, checksum verification, and `.local/hadoop-env.sh` generation.)

## Set up the Python environment

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Inside the activated `.venv`, `python` points to the virtual environment's interpreter. If you use Conda instead of `venv`, create an environment with `python=3.12` and run `python -m pip install -r requirements.txt`.

## Verify the build

Make sure both `.venv` and `.local/hadoop-env.sh` are active in your shell:

```sh
source .venv/bin/activate
source .local/hadoop-env.sh

# 1. Fast preflight check (Python, packages, data files, Java, Hadoop discovery)
python scripts/check_env.py

# 2. Unit test suite (uses isolated fixtures and mock/test similarity functions)
python -m unittest discover -s tests -v

# 3. Live Apache Hadoop Streaming smoke test
python hadoop_similarity.py --verify

# 4. Full reproduction and check against reference_results.json
python reproduce.py --check
```

A successful reproduction ends with:

```text
PASS: all numerical results and song labels match the recorded Hadoop baseline.
```

## Run the WebUI

With `.venv` and `.local/hadoop-env.sh` activated:

```sh
python webui.py
```

Open <http://127.0.0.1:8000>. Use `--port 8001` to pick another port, or press `Ctrl+C` to stop.

## Troubleshooting

- **`WARN util.NativeCodeLoader: Unable to load native-hadoop library for your platform...`**
  Harmless on macOS and ARM64 Linux. The official Hadoop archive only bundles native `.so` libraries for Linux x86_64; standalone Streaming jobs run normally with built-in Java classes.
- **macOS `Unable to locate a Java Runtime` or wrong Java version**
  macOS's `/usr/bin/java` is a stub unless a JDK is registered. Run `source .local/hadoop-env.sh` (from Option 1) or export `JAVA_HOME` explicitly to your JDK 11 `Contents/Home` directory.
- **macOS Gatekeeper warning after manual browser download**
  `scripts/setup_hadoop_unix.py` downloads via Python and does not trigger quarantine attributes. If you downloaded Hadoop or JDK manually in a browser and macOS blocks execution, remove the quarantine attribute on the extracted directory:
  ```sh
  xattr -dr com.apple.quarantine /path/to/hadoop-or-jdk
  ```
- **Homebrew Hadoop: `hadoop-streaming-*.jar` not found**
  Confirm `echo "$HADOOP_HOME"` ends in `/libexec`, not `/opt/hadoop` or `/usr/local/opt/hadoop`, or set `HADOOP_STREAMING_JAR` explicitly.
- **Python version mismatch when installing `requirements.txt`**
  `numpy==2.3.5` and `pillow==13.0.0` require Python 3.11–3.14. Verify `python --version` inside your activated virtual environment.
- **Missing `ensurepip` / `venv` on Debian or Ubuntu**
  Install `python3-venv` (or `python3.12-venv` matching your Python minor version) and recreate `.venv`.
- **Hadoop Streaming fails with Python path containing spaces**
  Move the repository (or `.venv`) to a directory without spaces, remove `.local/hadoop-env.sh`, and re-run `python3 scripts/setup_hadoop_unix.py`.
- **Different font appearance in `figure_1_tags.jpg` / `figure_2_paired_recall.jpg`**
  `figures.py` prefers `Times New Roman`, `Liberation Serif`, or `DejaVu Serif`, and falls back to Pillow's default font if none can be loaded directly by filename. Installing `fonts-liberation`/`fonts-dejavu-core` (Linux) provides serif fonts; numerical outputs and `reproduce.py --check` are unaffected.
- **Moving the repository**
  `.local/hadoop-env.sh` records absolute paths. If you move the repository, re-run `python3 scripts/setup_hadoop_unix.py` (cached archives are reused if still present) or update the paths in `.local/hadoop-env.sh`.
- **No Hadoop fallback**
  Keep `.local/hadoop-env.sh` sourced whenever starting `webui.py` or `reproduce.py`. The app fails explicitly rather than falling back to NumPy or Python MapReduce simulation.
