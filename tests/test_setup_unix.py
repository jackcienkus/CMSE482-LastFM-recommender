"""Unit tests for the macOS/Linux Hadoop setup and environment check helpers."""
import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_env
import hadoop_similarity
import setup_hadoop_unix as setup


class SetupHadoopUnixTests(unittest.TestCase):
    def test_detect_target_maps_macos_and_linux_architectures(self):
        self.assertEqual(setup.detect_target("Darwin", "arm64"), ("mac", "aarch64"))
        self.assertEqual(setup.detect_target("Darwin", "x86_64"), ("mac", "x64"))
        self.assertEqual(setup.detect_target("Linux", "x86_64"), ("linux", "x64"))
        self.assertEqual(setup.detect_target("Linux", "amd64"), ("linux", "x64"))
        self.assertEqual(setup.detect_target("Linux", "aarch64"), ("linux", "aarch64"))
        self.assertEqual(setup.detect_target("Linux", "arm64"), ("linux", "aarch64"))

    def test_detect_target_rejects_windows_and_unknown_platforms(self):
        with self.assertRaisesRegex(RuntimeError, "setup_hadoop_wsl.py"):
            setup.detect_target("Windows", "AMD64")
        with self.assertRaisesRegex(RuntimeError, "Unsupported operating system"):
            setup.detect_target("FreeBSD", "amd64")
        with self.assertRaisesRegex(RuntimeError, "Unsupported CPU architecture"):
            setup.detect_target("Linux", "riscv64")

    def test_parse_sha512_handles_gnu_and_bsd_formats(self):
        digest = "A" * 128
        self.assertEqual(setup.parse_sha512(f"{digest}  hadoop-3.4.2.tar.gz\n"), digest.lower())
        self.assertEqual(setup.parse_sha512(f"SHA512 (hadoop-3.4.2.tar.gz) = {digest}\n"), digest.lower())
        with self.assertRaises(ValueError):
            setup.parse_sha512("not a checksum")

    def test_select_temurin_asset_picks_matching_tarball_and_checksum(self):
        release = {
            "assets": [
                {"name": "OpenJDK11U-jdk_aarch64_mac_hotspot_11.0.25_9.pkg", "browser_download_url": "pkg"},
                {"name": "OpenJDK11U-jdk_aarch64_mac_hotspot_11.0.25_9.tar.gz", "browser_download_url": "mac-arm"},
                {"name": "OpenJDK11U-jdk_aarch64_mac_hotspot_11.0.25_9.tar.gz.sha256.txt", "browser_download_url": "mac-arm-sha"},
                {"name": "OpenJDK11U-jdk_x64_linux_hotspot_11.0.25_9.tar.gz", "browser_download_url": "lin-x64"},
                {"name": "OpenJDK11U-jdk_x64_linux_hotspot_11.0.25_9.tar.gz.sha256.txt", "browser_download_url": "lin-x64-sha"},
            ]
        }
        asset, sha = setup.select_temurin_asset(release, "mac", "aarch64")
        self.assertEqual((asset["browser_download_url"], sha["browser_download_url"]), ("mac-arm", "mac-arm-sha"))
        asset, sha = setup.select_temurin_asset(release, "linux", "x64")
        self.assertEqual((asset["browser_download_url"], sha["browser_download_url"]), ("lin-x64", "lin-x64-sha"))
        with self.assertRaisesRegex(RuntimeError, "No Eclipse Temurin JDK 11 archive"):
            setup.select_temurin_asset(release, "linux", "aarch64")

    def test_resolve_java_home_supports_linux_and_macos_layouts(self):
        with tempfile.TemporaryDirectory() as directory:
            linux_jdk = Path(directory) / "linux-jdk"
            (linux_jdk / "bin").mkdir(parents=True)
            (linux_jdk / "bin" / "java").write_text("", encoding="utf-8")
            self.assertEqual(setup.resolve_java_home(linux_jdk), linux_jdk.resolve())

            mac_jdk = Path(directory) / "mac-jdk"
            (mac_jdk / "Contents" / "Home" / "bin").mkdir(parents=True)
            (mac_jdk / "Contents" / "Home" / "bin" / "java").write_text("", encoding="utf-8")
            self.assertEqual(setup.resolve_java_home(mac_jdk), (mac_jdk / "Contents" / "Home").resolve())

            empty = Path(directory) / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(RuntimeError, "Could not find bin/java"):
                setup.resolve_java_home(empty)

    def test_render_env_script_quotes_spaces_and_uses_lf(self):
        script = setup.render_env_script(
            "/opt/my jdk/Contents/Home",
            "/opt/hadoop 3.4.2",
            "/opt/hadoop 3.4.2/share/hadoop/tools/lib/hadoop-streaming-3.4.2.jar",
        )
        self.assertNotIn("\r", script)
        self.assertIn("export JAVA_HOME='/opt/my jdk/Contents/Home'", script)
        self.assertIn("export HADOOP_HOME='/opt/hadoop 3.4.2'", script)
        self.assertIn(
            "export HADOOP_STREAMING_JAR='/opt/hadoop 3.4.2/share/hadoop/tools/lib/hadoop-streaming-3.4.2.jar'",
            script,
        )
        self.assertIn('export PATH="$HADOOP_HOME/bin:$PATH"', script)

    def test_hadoop_runtime_components_include_streaming_jar(self):
        components = setup.hadoop_runtime_components("3.4.2")
        self.assertIn("hadoop-3.4.2/bin", components)
        self.assertIn("hadoop-3.4.2/libexec", components)
        self.assertIn("hadoop-3.4.2/share/hadoop/tools/lib/hadoop-streaming-3.4.2.jar", components)

    def test_fetch_hadoop_checksum_falls_back_to_archive_mirror(self):
        digest = "b" * 128
        calls = []

        def fake_fetch(url):
            calls.append(url)
            if "downloads.apache.org" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return f"{digest}  hadoop-3.4.2.tar.gz\n".encode("ascii")

        with patch.object(setup, "fetch", side_effect=fake_fetch):
            actual, base = setup.fetch_hadoop_checksum_and_base("hadoop-3.4.2.tar.gz")
        self.assertEqual(actual, digest)
        self.assertIn("archive.apache.org", base)
        self.assertEqual(len(calls), 2)

    def test_download_verifies_checksum_and_cleans_up_on_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "archive.tar.gz"
            payload = b"valid-payload"
            good_digest = hashlib.sha256(payload).hexdigest()

            class FakeResponse(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            with patch.object(setup.urllib.request, "urlopen", return_value=FakeResponse(payload)):
                setup.download("https://example.invalid/archive.tar.gz", target, good_digest, "sha256")
            self.assertEqual(target.read_bytes(), payload)

            # Cached verified file skips network fetch.
            with patch.object(setup.urllib.request, "urlopen", side_effect=AssertionError("should not fetch")):
                setup.download("https://example.invalid/archive.tar.gz", target, good_digest, "sha256")

            bad_target = Path(directory) / "bad.tar.gz"
            with patch.object(setup.urllib.request, "urlopen", return_value=FakeResponse(b"corrupt")):
                with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                    setup.download("https://example.invalid/bad.tar.gz", bad_target, good_digest, "sha256")
            self.assertFalse(bad_target.exists())
            self.assertFalse(bad_target.with_name("bad.tar.gz.part").exists())


class CheckEnvTests(unittest.TestCase):
    def test_check_data_accepts_gzipped_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            (data_dir / "triplets_file.csv.gz").write_bytes(b"")
            (data_dir / "unique_tracks.txt").write_text("", encoding="utf-8")
            (data_dir / "id_lists_lastfm.tar.gz").write_bytes(b"")
            results = check_env.check_data(data_dir)
            statuses = [ok for ok, _ in results]
            self.assertEqual(statuses, [True, True, False, True])

    def test_check_hadoop_reports_homebrew_hint_when_jar_missing(self):
        with patch.object(check_env.os, "name", "posix"), \
                patch.object(check_env.platform, "system", return_value="Darwin"), \
                patch.object(hadoop_similarity, "find_hadoop_streaming", return_value=("/opt/homebrew/bin/hadoop", None)):
            ok, message = check_env.check_hadoop()
        self.assertFalse(ok)
        self.assertIn("libexec", message)

    def test_check_hadoop_runs_version_when_discovered(self):
        fake = SimpleNamespace(returncode=0, stdout="Hadoop 3.4.2\nSubversion ...", stderr="")
        with patch.object(check_env.os, "name", "posix"), \
                patch.object(hadoop_similarity, "find_hadoop_streaming", return_value=("/opt/hadoop/bin/hadoop", "/opt/hadoop/streaming.jar")), \
                patch.object(check_env.subprocess, "run", return_value=fake):
            ok, message = check_env.check_hadoop()
        self.assertTrue(ok)
        self.assertIn("Hadoop 3.4.2", message)

    def test_check_java_handles_missing_and_non_11_versions(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(check_env.shutil, "which", return_value=None):
            ok, message = check_env.check_java()
        self.assertFalse(ok)
        self.assertIn("Java not found", message)

        with tempfile.TemporaryDirectory() as directory:
            java_home = Path(directory)
            bin_dir = java_home / "bin"
            bin_dir.mkdir()
            exe_name = "java.exe" if os.name == "nt" else "java"
            (bin_dir / exe_name).write_text("", encoding="utf-8")
            fake = SimpleNamespace(returncode=0, stdout="", stderr='openjdk version "17.0.12" 2024-07-16\n')
            with patch.dict(os.environ, {"JAVA_HOME": str(java_home)}, clear=True), \
                    patch.object(check_env.subprocess, "run", return_value=fake):
                ok, message = check_env.check_java()
            self.assertTrue(ok)
            self.assertIn("JDK 11", message)


if __name__ == "__main__":
    unittest.main()
