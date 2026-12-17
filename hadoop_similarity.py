"""Compute pairwise cosine similarity via a 3-stage Hadoop Streaming MapReduce pipeline.

Job 1 (norm):    group sparse entries by row ID, L2-normalize each row vector,
                 and re-key entries by column ID for inverted-index joins.
Job 2 (cooccur): group normalized entries by column ID and emit partial dot
                 products for every co-occurring pair (row_a < row_b).
Job 3 (sum):     sum partial dot products per pair to yield cosine similarity.

Production calls require the real Hadoop framework in standalone mode. The
Python shuffle-and-sort simulator is an explicitly named unit-test helper only.
On Windows, a configured WSL runtime runs the same Hadoop Streaming jobs.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid

HERE = Path(__file__).resolve().parent
RUNTIME_CONFIG = HERE / ".local" / "hadoop-runtime.json"


def norm_map(stdin, stdout):
    """Map: pass through `row_id\\tcol_id\\tvalue` keyed by `row_id`."""
    for raw in stdin:
        line = raw.strip()
        if line:
            stdout.write(line + "\n")


def norm_reduce(stdin, stdout):
    """Reduce by `row_id`: L2-normalize each row and emit `col_id\\trow_id\\tnorm_val`."""
    current_row = None
    entries = []

    def flush():
        if not entries:
            return
        norm = math.sqrt(sum(val * val for _, val in entries))
        if norm == 0.0:
            return
        for col_id, val in entries:
            stdout.write(f"{col_id}\t{current_row}\t{val / norm!r}\n")

    for raw in stdin:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        row_id, col_id, value = line.split("\t", 2)
        if row_id != current_row:
            flush()
            current_row = row_id
            entries = []
        entries.append((col_id, float(value)))
    flush()


def cooccur_map(stdin, stdout):
    """Map: pass through `col_id\\trow_id\\tnorm_val` keyed by `col_id`."""
    for raw in stdin:
        line = raw.strip()
        if line:
            stdout.write(line + "\n")


def cooccur_reduce(stdin, stdout, query_count=None):
    """Reduce by `col_id`: emit `(row_a, row_b)\\tpartial_product` for co-occurring rows."""
    current_col = None
    postings = []

    def flush():
        if len(postings) < 2:
            return
        ordered = sorted(postings, key=lambda item: item[0])
        if query_count is not None:
            queries = [(row, val) for row, val in ordered if row < query_count]
            references = [(row, val) for row, val in ordered if row >= query_count]
            for row_a, val_a in queries:
                for row_b, val_b in references:
                    stdout.write(f"{row_a},{row_b}\t{val_a * val_b!r}\n")
            return
        for i in range(len(ordered) - 1):
            row_a, val_a = ordered[i]
            for j in range(i + 1, len(ordered)):
                row_b, val_b = ordered[j]
                stdout.write(f"{row_a},{row_b}\t{val_a * val_b!r}\n")

    for raw in stdin:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        col_id, row_id, value = line.split("\t", 2)
        if col_id != current_col:
            flush()
            current_col = col_id
            postings = []
        postings.append((int(row_id), float(value)))
    flush()


def sum_map(stdin, stdout):
    """Map: pass through `row_a,row_b\\tpartial_product` keyed by pair."""
    for raw in stdin:
        line = raw.strip()
        if line:
            stdout.write(line + "\n")


def sum_reduce(stdin, stdout):
    """Reduce by pair: sum partial dot products to output `row_a\\trow_b\\tsimilarity`."""
    current_pair = None
    total = 0.0

    def flush():
        if current_pair is None:
            return
        row_a, row_b = current_pair.split(",", 1)
        clipped = min(1.0, max(0.0, total))
        stdout.write(f"{row_a}\t{row_b}\t{clipped!r}\n")

    for raw in stdin:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        pair, partial = line.split("\t", 1)
        if pair != current_pair:
            flush()
            current_pair = pair
            total = 0.0
        total += float(partial)
    flush()


STAGES = {
    "norm-map": norm_map,
    "norm-reduce": norm_reduce,
    "cooccur-map": cooccur_map,
    "cooccur-reduce": cooccur_reduce,
    "sum-map": sum_map,
    "sum-reduce": sum_reduce,
}


def _shuffle_and_sort(text):
    """Simulate Hadoop MapReduce shuffle-and-sort by primary tab-delimited key."""
    lines = [line for line in text.splitlines() if line]
    lines.sort(key=lambda line: line.split("\t", 1)[0])
    return "\n".join(lines) + ("\n" if lines else "")


def _run_local_stage(mapper, reducer, input_text):
    mapped = io.StringIO()
    mapper(io.StringIO(input_text), mapped)
    sorted_text = _shuffle_and_sort(mapped.getvalue())
    reduced = io.StringIO()
    reducer(io.StringIO(sorted_text), reduced)
    return reduced.getvalue()


def _matrix_to_triples(rows):
    import numpy as np

    n_rows, _ = rows.shape
    lines = []
    nz_rows, nz_cols = np.nonzero(rows)
    for r, c in zip(nz_rows.tolist(), nz_cols.tolist()):
        lines.append(f"{r}\t{c}\t{float(rows[r, c])!r}")
    row_norms = np.linalg.norm(rows, axis=1)
    return "\n".join(lines) + ("\n" if lines else ""), n_rows, row_norms


def _parse_similarity_output(text, n_rows, row_norms, query_count=None):
    import numpy as np

    shape = (n_rows, n_rows) if query_count is None else (query_count, n_rows - query_count)
    similarity = np.zeros(shape, dtype=np.float64)
    if query_count is None:
        for i in range(n_rows):
            if row_norms[i] > 0:
                similarity[i, i] = 1.0
    for raw in text.splitlines():
        if not raw.strip():
            continue
        row_a_s, row_b_s, score_s = raw.split("\t", 2)
        row_a, row_b, score = int(row_a_s), int(row_b_s), float(score_s)
        if not (0 <= row_a < row_b < n_rows) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid Hadoop similarity output.")
        if query_count is None:
            similarity[row_a, row_b] = score
            similarity[row_b, row_a] = score
        else:
            if not (row_a < query_count <= row_b):
                raise ValueError("Unexpected pair in Hadoop cross-similarity output.")
            similarity[row_a, row_b - query_count] = score
    return similarity


def local_mapreduce_similarity(rows):
    """Unit-test simulator; this does not execute Hadoop or establish compliance."""
    import numpy as np

    triples, n_rows, row_norms = _matrix_to_triples(np.asarray(rows, dtype=np.float64))
    normalized = _run_local_stage(norm_map, norm_reduce, triples)
    partials = _run_local_stage(cooccur_map, cooccur_reduce, normalized)
    output = _run_local_stage(sum_map, sum_reduce, partials)
    return _parse_similarity_output(output, n_rows, row_norms)


def find_hadoop_streaming():
    """Discover a native Hadoop installation without choosing a simulator."""
    hadoop_home = os.environ.get("HADOOP_HOME")
    home_bin = Path(hadoop_home) / "bin" / ("hadoop.cmd" if os.name == "nt" else "hadoop") if hadoop_home else None
    hadoop_bin = str(home_bin) if home_bin and home_bin.is_file() else shutil.which("hadoop")
    if not hadoop_bin:
        return None, None
    candidates = []
    env_jar = os.environ.get("HADOOP_STREAMING_JAR")
    if env_jar:
        candidates.append(Path(env_jar))
    if hadoop_home:
        candidates.extend(Path(hadoop_home).glob("share/hadoop/tools/lib/hadoop-streaming-*.jar"))
    elif hadoop_bin:
        candidates.extend(Path(hadoop_bin).resolve().parent.parent.glob("share/hadoop/tools/lib/hadoop-streaming-*.jar"))
    for candidate in candidates:
        if candidate.is_file():
            return hadoop_bin, str(candidate)
    return hadoop_bin, None


def _run_hadoop_jobs(input_path, output_path, hadoop_bin, streaming_jar, evidence_dir, query_count=None):
    """Run genuine standalone Hadoop jobs. This worker uses only the standard library."""
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    manifest = {"backend": "apache-hadoop-streaming", "mode": "standalone", "success": False,
                "query_count": query_count, "jobs": [],
                "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest()}
    manifest_path = evidence_dir / "execution.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    version = subprocess.run([hadoop_bin, "version"], capture_output=True, text=True)
    if version.returncode or not version.stdout.strip():
        raise RuntimeError("Unable to execute Hadoop version check.\n" + version.stderr[-3000:])
    manifest["hadoop_version"] = version.stdout.splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="lastfm-hadoop-") as tmp:
        tmp_path = Path(tmp)
        in_dir = tmp_path / "input"
        in_dir.mkdir()
        shutil.copyfile(input_path, in_dir / "matrix.tsv")

        jobs = [
            ("norm-map", "norm-reduce", in_dir, tmp_path / "stage1"),
            ("cooccur-map", "cooccur-reduce", tmp_path / "stage1", tmp_path / "stage2"),
            ("sum-map", "sum-reduce", tmp_path / "stage2", tmp_path / "stage3"),
        ]
        try:
            for index, (mapper_stage, reducer_stage, src, dst) in enumerate(jobs, start=1):
                mapper = [sys.executable, script.name, "--stage", mapper_stage]
                reducer = [sys.executable, script.name, "--stage", reducer_stage]
                if reducer_stage == "cooccur-reduce" and query_count is not None:
                    reducer.extend(["--query-count", str(query_count)])
                cmd = [
                    hadoop_bin, "jar", streaming_jar,
                    "-D", "mapreduce.framework.name=local",
                    "-D", "fs.defaultFS=file:///",
                    "-D", "mapreduce.job.reduces=1",
                    "-files", script.as_uri(),
                    "-mapper", shlex.join(mapper),
                    "-reducer", shlex.join(reducer),
                    "-input", src.as_uri(),
                    "-output", dst.as_uri(),
                ]
                completed = subprocess.run(cmd, capture_output=True, text=True)
                log_name = f"stage-{index}.log"
                (evidence_dir / log_name).write_text(completed.stdout + completed.stderr, encoding="utf-8")
                manifest["jobs"].append({"stage": index, "command": cmd,
                                         "returncode": completed.returncode, "log": log_name})
                if completed.returncode:
                    raise RuntimeError(f"Hadoop stage {index} failed; see {evidence_dir / log_name}.\n"
                                       + completed.stderr[-3000:])
                if not (dst / "_SUCCESS").is_file() or not list(dst.glob("part-*")):
                    raise RuntimeError(f"Hadoop stage {index} returned without complete output; see {evidence_dir / log_name}.")
            parts = [path.read_text(encoding="utf-8") for path in sorted((tmp_path / "stage3").glob("part-*"))]
            Path(output_path).write_text("\n".join(parts), encoding="utf-8")
            manifest["success"] = True
        finally:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _wsl_path(path, distribution):
    completed = subprocess.run(
        ["wsl.exe", "--distribution", distribution, "--exec", "wslpath", "-a", str(Path(path).resolve())],
        capture_output=True, text=True,
    )
    if completed.returncode or not completed.stdout.strip():
        raise RuntimeError("Unable to access the configured WSL distribution.\n" + completed.stderr[-2000:])
    return completed.stdout.strip()


def _run_wsl_jobs(input_path, output_path, evidence_dir, config, query_count):
    distribution = config["wsl_distribution"]
    script = _wsl_path(__file__, distribution)
    command = ["wsl.exe", "--distribution", distribution, "--exec", "env",
               f"JAVA_HOME={config['java_home']}", f"HADOOP_HOME={config['hadoop_home']}",
               "python3", script, "--run-job", _wsl_path(input_path, distribution),
               _wsl_path(output_path, distribution), "--evidence-dir", _wsl_path(evidence_dir, distribution)]
    if query_count is not None:
        command.extend(["--query-count", str(query_count)])
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode:
        raise RuntimeError(f"Hadoop WSL execution failed; evidence directory: {evidence_dir}.\n"
                           + completed.stderr[-4000:])


def _validated_rows(rows):
    import numpy as np

    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or not np.all(np.isfinite(rows)) or np.any(rows < 0):
        raise ValueError("Hadoop cosine input must be a finite, nonnegative two-dimensional matrix.")
    return rows


def hadoop_streaming_similarity(rows, hadoop_bin=None, streaming_jar=None, *, evidence_dir=None, query_count=None):
    """Run genuine Hadoop, failing clearly if no native or configured WSL runtime exists."""
    rows = _validated_rows(rows)
    config = None
    if not hadoop_bin or not streaming_jar:
        if os.name == "nt" and RUNTIME_CONFIG.is_file():
            config = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
            if not all(isinstance(config.get(key), str) and config[key]
                       for key in ("wsl_distribution", "java_home", "hadoop_home")):
                raise ValueError(f"Incomplete Hadoop runtime configuration: {RUNTIME_CONFIG}")
        else:
            hadoop_bin, streaming_jar = find_hadoop_streaming()
    if config is None and (not hadoop_bin or not streaming_jar):
        raise FileNotFoundError("Apache Hadoop and its Streaming JAR are required. Configure HADOOP_HOME "
                                "or the project's .local/hadoop-runtime.json WSL runtime. "
                                "No Python simulation fallback is used.")
    evidence_root = Path(evidence_dir) if evidence_dir is not None else HERE / ".local" / "hadoop-runs"
    run_dir = evidence_root.resolve() / f"run-{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True)
    triples, n_rows, row_norms = _matrix_to_triples(rows)
    with tempfile.TemporaryDirectory(prefix="lastfm-streaming-") as tmp:
        input_path, output_path = Path(tmp) / "matrix.tsv", Path(tmp) / "similarities.tsv"
        input_path.write_text(triples, encoding="utf-8")
        if config is not None:
            _run_wsl_jobs(input_path, output_path, run_dir, config, query_count)
        else:
            _run_hadoop_jobs(input_path, output_path, hadoop_bin, streaming_jar, run_dir, query_count)
        if not output_path.is_file():
            raise RuntimeError(f"Hadoop produced no result file; see {run_dir}.")
        return _parse_similarity_output(output_path.read_text(encoding="utf-8"), n_rows, row_norms, query_count)


def compute_similarity(rows, *, evidence_dir=None):
    """Pairwise cosine similarity computed exclusively through Apache Hadoop."""
    return hadoop_streaming_similarity(rows, evidence_dir=evidence_dir)


def compute_cross_similarity(query_rows, reference_rows, *, evidence_dir=None):
    """Compute query/reference similarities through Hadoop without reference/reference products."""
    import numpy as np

    queries, references = _validated_rows(query_rows), _validated_rows(reference_rows)
    if queries.shape[1] != references.shape[1]:
        raise ValueError("Query and reference matrices must have the same feature count.")
    return hadoop_streaming_similarity(np.vstack((queries, references)), evidence_dir=evidence_dir,
                                      query_count=len(queries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGES), help="Run a single MapReduce stage over stdin/stdout.")
    parser.add_argument("--query-count", type=int, help="Emit only query/reference pairs (internal worker option).")
    parser.add_argument("--run-job", nargs=2, metavar=("INPUT", "OUTPUT"), help="Run Hadoop on sparse triples (internal WSL worker).")
    parser.add_argument("--evidence-dir", type=Path, help="Directory for Hadoop execution manifests and stage logs.")
    parser.add_argument("--verify", action="store_true", help="Verify real Hadoop similarity against NumPy.")
    args = parser.parse_args()

    if args.stage:
        if args.stage == "cooccur-reduce":
            cooccur_reduce(sys.stdin, sys.stdout, args.query_count)
        else:
            STAGES[args.stage](sys.stdin, sys.stdout)
        return
    if args.run_job:
        hadoop_bin, streaming_jar = find_hadoop_streaming()
        if not hadoop_bin or not streaming_jar:
            raise FileNotFoundError("Hadoop CLI or Streaming JAR is missing inside the configured runtime.")
        _run_hadoop_jobs(*args.run_job, hadoop_bin, streaming_jar, args.evidence_dir, args.query_count)
        return
    if args.verify:
        import numpy as np

        from reproduce import cosine_similarity
        rng = np.random.default_rng(482)
        sample = rng.integers(0, 5, size=(40, 25)).astype(np.float64)
        expected = cosine_similarity(sample)
        actual = compute_similarity(sample, evidence_dir=args.evidence_dir)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        print("PASS: Apache Hadoop Streaming similarity matches reference cosine_similarity.")


if __name__ == "__main__":
    main()
