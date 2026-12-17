"""Install a project-local Apache Hadoop/Temurin runtime for an existing WSL distro.

Run with Python on Windows. No administrator privileges or system configuration
changes are needed. Archives are verified against their publisher's checksums.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
HADOOP_VERSION = "3.4.2"


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "CSE482-runtime-setup"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def download(url, path, expected, algorithm):
    if path.exists():
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual.lower() == expected.lower():
            print(f"Verified cached {path.name}", flush=True)
            return
    print(f"Downloading {path.name}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "CSE482-runtime-setup"})
    with urllib.request.urlopen(request, timeout=120) as source, path.open("wb") as dest:
        while chunk := source.read(1024 * 1024):
            dest.write(chunk)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, algorithm).hexdigest()
    if actual.lower() != expected.lower():
        raise RuntimeError(f"Checksum mismatch for {path}; archive was not extracted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distribution", default="Ubuntu")
    args = parser.parse_args()
    prefix = ["wsl.exe", "--distribution", args.distribution, "--exec"]
    subprocess.run(prefix + ["python3", "--version"], check=True)
    runtime = ROOT / ".local" / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    linux_runtime = subprocess.check_output(
        prefix + ["wslpath", "-a", str(runtime)], text=True
    ).strip()

    base = f"https://downloads.apache.org/hadoop/common/hadoop-{HADOOP_VERSION}"
    filename = f"hadoop-{HADOOP_VERSION}.tar.gz"
    checksum_text = fetch(f"{base}/{filename}.sha512").decode("ascii")
    checksum = next(word for word in checksum_text.replace("=", " ").split()
                    if len(word) == 128 and all(c in "0123456789abcdefABCDEF" for c in word))
    archive = runtime / filename
    download(f"{base}/{filename}", archive, checksum, "sha512")
    hadoop_dir = f"{linux_runtime}/hadoop-{HADOOP_VERSION}"
    ready = runtime / f"hadoop-{HADOOP_VERSION}" / ".runtime-ready"
    if not ready.exists():
        print("Extracting Apache Hadoop", flush=True)
        # The complete archive includes a very large HTML documentation tree.
        # Extract only official runtime components, without changing their files.
        components = [f"hadoop-{HADOOP_VERSION}/{name}" for name in (
            "bin", "etc", "libexec", "share/hadoop/common", "share/hadoop/hdfs",
            "share/hadoop/mapreduce", "share/hadoop/yarn",
            f"share/hadoop/tools/lib/hadoop-streaming-{HADOOP_VERSION}.jar",
            "LICENSE-binary", "NOTICE-binary", "NOTICE.txt", "README.txt",
        )]
        subprocess.run(prefix + ["tar", "-xzf", f"{linux_runtime}/{filename}",
                                  "-C", linux_runtime, *components], check=True)
        ready.write_text(checksum + "\n", encoding="ascii")

    release = json.loads(fetch("https://api.github.com/repos/adoptium/temurin11-binaries/releases/latest"))
    asset = next(item for item in release["assets"]
                 if item["name"].startswith("OpenJDK11U-jdk_x64_linux_hotspot_")
                 and item["name"].endswith(".tar.gz"))
    checksum_asset = next(item for item in release["assets"]
                          if item["name"] == asset["name"] + ".sha256.txt")
    package = {"name": asset["name"], "link": asset["browser_download_url"],
               "checksum": fetch(checksum_asset["browser_download_url"]).decode("ascii").split()[0]}
    jdk_archive = runtime / package["name"]
    download(package["link"], jdk_archive, package["checksum"], "sha256")
    java_dir = runtime / "java"
    java_dir.mkdir(exist_ok=True)
    java_ready = java_dir / ".runtime-ready"
    if not java_ready.exists():
        print("Extracting Eclipse Temurin JDK", flush=True)
        subprocess.run(prefix + ["tar", "-xzf", f"{linux_runtime}/{package['name']}",
                                  "-C", f"{linux_runtime}/java", "--strip-components=1"], check=True)
        java_ready.write_text(package["checksum"] + "\n", encoding="ascii")
    config = {
        "wsl_distribution": args.distribution,
        "hadoop_home": hadoop_dir,
        "java_home": f"{linux_runtime}/java",
    }
    (ROOT / ".local" / "hadoop-runtime.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    subprocess.run(prefix + ["env", f"JAVA_HOME={config['java_home']}",
                             f"{hadoop_dir}/bin/hadoop", "version"], check=True)
    print("Hadoop runtime configured in .local/hadoop-runtime.json", flush=True)


if __name__ == "__main__":
    main()
