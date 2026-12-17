# Taste Profile music recommendations with Last.fm tags

This package recreates Jack Cienkus's CSE 482 project. It combines a Taste Profile listening extract with Million Song Dataset track mappings and Last.fm tags from the Lakh Pianoroll label archive. The listening records are Taste Profile data, not Last.fm user histories. All four inputs are in `data/`.

Note: macOS and Linux instructions were unable to be tested, as I only have access to Windows computers.

## Set up Hadoop

Analysis and recommendation similarity calculations require actual Apache Hadoop Streaming. The pipeline uses Hadoop's standalone mode (`mapreduce.framework.name=local`, `fs.defaultFS=file:///`), which runs the Hadoop framework on one machine. It does not claim a distributed cluster deployment. Missing or failed Hadoop execution produces an error; there is no automatic NumPy or Python MapReduce fallback.

On Windows, use an existing Ubuntu WSL distribution with Python 3. From this project directory, run:

```sh
python scripts/setup_hadoop_wsl.py --distribution Ubuntu
```

The setup script downloads Apache Hadoop 3.4.2 and Eclipse Temurin JDK 11, verifies their publisher checksums, extracts them under `.local/runtime/`, and writes `.local/hadoop-runtime.json`. It does not install WSL or change system Java settings. Keep this project at the configured location, or rerun setup after moving it. The Windows Python environment runs the application; WSL executes Hadoop and the standard-library-only mapper/reducer scripts.

On macOS or Linux, run the project-local setup script (or install JDK 11 and Apache Hadoop manually) and load the generated environment file before running the Python commands below:

```sh
python3 scripts/setup_hadoop_unix.py
source .local/hadoop-env.sh
```

On macOS/Linux, Hadoop is discovered from `HADOOP_HOME` (or `PATH`) and `HADOOP_STREAMING_JAR` rather than `.local/hadoop-runtime.json`. See [docs/macos-linux-setup.md](docs/macos-linux-setup.md) for Homebrew (macOS), system package (Linux), virtual environment, preflight check (`python scripts/check_env.py`), and troubleshooting instructions, and see [Apache's standalone setup documentation](https://hadoop.apache.org/docs/r3.4.2/hadoop-project-dist/hadoop-common/SingleCluster.html).

## Use the WebUI

After setting up Hadoop, install the requirements and start the local server:

```sh
python -m pip install -r requirements.txt
python webui.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The interface uses text and tables, with no logos, images, charts, external fonts, or frontend dependencies. Create a local account or sign in to view your rated songs, get unrated song recommendations (using user neighbors, item neighbors, or items + Last.fm tags), find users with similar listening preferences, download outputs, and run the analysis. Select **Run analysis** to recompute all four methods; the page stays responsive while the analysis runs. Runs using the packaged data are checked against `reference_results.json` before new outputs are saved. Saved results loaded at startup are labeled as unverified in the current session.

Download the displayed results as CSV or JSON. Expand the study details to read paired comparisons, song neighbors, and the method. A failed run keeps the previous successful results available. Only one analysis runs at a time.

The server accepts local connections only. Stop it with `Ctrl+C`. Use `python webui.py --port 8001` to choose another port. `--data-dir PATH` and `--out-dir PATH` select custom input and output directories; custom input data is not checked against the packaged reference. `--auth-db PATH` selects the SQLite file for local accounts and user ratings (default `.local/users.sqlite3`). Sessions are held in memory and expire after eight hours or when the server restarts; login/logout events are not stored in SQLite. WebUI runs save `results.json` and `model_metrics.csv`. Use the command below when you also need the report's JPEG figures.

The website displays up to ten unrated songs and up to ten similar listeners when matching evidence is available. Accounts with no ratings must rate songs or load a Taste Profile sample before recommendations are available. Sample loading replaces the account's existing ratings.

## Run the analysis

Open a terminal or Anaconda Prompt in the folder containing `reproduce.py`. Set up Hadoop as described above and use a Python environment compatible with `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python reproduce.py --check
```

The default command computes user-user, item-item, and tag-vector cosine similarities through the 3-stage Hadoop Streaming pipeline in `hadoop_similarity.py`. `--use-hadoop` remains accepted for compatibility, but Hadoop is always required. The website also uses Hadoop for item/tag matrices and active-user similarities; cached results avoid repeating unchanged work.

Each Hadoop similarity run records a manifest and per-stage logs. CLI runs save these under `results/hadoop-evidence/` by default; `--hadoop-evidence-dir PATH` selects another location. The manifest identifies actual Hadoop commands, job outcomes, and the standalone execution mode. A small framework check is available with `python hadoop_similarity.py --verify`.

The script prints a table of model scores. A successful check ends with `PASS: all numerical results and song labels match the recorded Hadoop baseline.` The check compares freshly computed results with `reference_results.json`, recorded from actual Hadoop execution. Omit `--check` to run the analysis independently of the reference file.

The previous NumPy baseline is retained separately as `reference_results_numpy.json`. Hadoop's floating-point summation order changes one hybrid neighborhood selection at a nearly tied top-30 boundary, adding one held-out hit (963 rather than 962). The recorded Hadoop baseline reflects that measured result instead of treating the previous NumPy output as the Hadoop result.

## What the script reproduces

1. Read 2,000,000 listener–song records. Match song IDs to track IDs, remove ambiguous and flagged matches, and retain tracks with Last.fm tags. This leaves 830 songs and 230,344 listener–song pairs.
2. Select 2,000 of the 7,333 listeners with at least eight eligible songs by sorting a SHA-256 hash of their IDs. Hold out one fifth of each listener's songs, rounded down, using a separate hash. The split yields 22,136 training pairs and 4,402 held-out pairs.
3. Rank unseen songs using popularity, user neighbors, item neighbors, and item neighbors with Last.fm tags. Each neighborhood uses the 30 most similar other users or songs. The hybrid combines listening and tag similarities with weights of 0.80 and 0.20.
4. Compute Recall@10 and NDCG@10 for each listener and average across listeners. Count recovered held-out pairs and distinct recommended songs. Estimate paired Recall@10 differences using 2,000 bootstrap resamples of listeners with seed 482. Recreate the nearest-song example and both report figures.

| Method | Recall@10 | NDCG@10 | Held-out hits | Distinct songs shown |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.1738 | 0.1107 | 806 | 38 |
| User neighbors | 0.2140 | 0.1499 | 960 | 561 |
| Item neighbors | 0.2149 | 0.1498 | 975 | 829 |
| Items + Last.fm tags | 0.2110 | 0.1511 | 963 | 830 |

These scores evaluate the offline models on the fixed held-out split. The interactive recommender uses the full selected cohort, explicit or mapped 1–5 ratings, and additional support adjustments when ranking songs. Its item neighborhoods are selected from the active user's rated songs. The offline scores do not directly measure the interactive model's accuracy.

The hybrid's NDCG@10 is the highest observed value in this experiment, but only Recall@10 differences have bootstrap intervals. Hybrid coverage rises from 829 to 830 distinct songs relative to item neighbors; no separate long-tail exposure measure is computed. The study includes listeners with at least eight eligible songs and does not evaluate users with no listening history.

## Outputs

| File under `results/` | Contents |
| --- | --- |
| `model_metrics.csv` | Four recommendation methods with full-precision scores, hits and distinct songs shown |
| `results.json` | Join and split counts, listener and tag summaries, model metrics, paired bootstrap intervals, and the song-neighbor example |
| `figure_1_tags.jpg` | Counts and shares for the five most frequent tags |
| `figure_2_paired_recall.jpg` | Mean differences in Recall@10 with 95% bootstrap intervals |
| `hadoop-evidence/` | Per-run manifests and stage logs from actual Hadoop Streaming execution |

## Data sources

| Packaged input | Source and scope |
| --- | --- |
| `triplets_file.csv.gz` | All 2,000,000 rows of the 10,000-song extract used in the report. [Turi Taste Profile extract](https://github.com/Nupur-Srivastava/Million-Songs-Dataset/blob/main/triplets_file.rar), drawn from the [Echo Nest Taste Profile subset](https://millionsongdataset.com/tasteprofile/). |
| `unique_tracks.txt.gz` | All 10,269 catalog rows for those 10,000 song IDs. This includes every competing mapping needed to detect ambiguity. The full catalog also works as input. The accompanying `MSD-LICENSE.txt` comes from the source archive. [Million Song Dataset track mappings](https://huggingface.co/datasets/RichardErkhov/The_Million_Song_Dataset/blob/main/AdditionalFiles.tar.gz) |
| `id_lists_lastfm.tar.gz` | Archive of track IDs for common Last.fm tags, derived and distributed as [Lakh Pianoroll Dataset labels](https://hermandong.com/lakh-pianoroll-dataset/labels.html). Keep this file compressed. |
| `sid_mismatches.txt.gz` | Published list of suspect song–track associations. [MSD song–track mismatches](https://github.com/PrecipiceBlades/Recommendation-System-with-Million-Song-Dataset/blob/master/sid_mismatches.txt) |

To use original source files, put the four inputs in one directory and pass `--data-dir PATH`. The CSV and the two text files can be plain or gzip-compressed. To write outputs elsewhere, pass `--out-dir PATH`.

## Verify changes

```sh
python -m unittest discover -s tests -v
python reproduce.py --check
```

The focused tests cover deterministic ranking, small candidate sets, bootstrap results, the WebUI's run lifecycle and HTTP routes, and failure behavior when Hadoop is unavailable. Isolated unit tests use explicit test similarity functions. `python hadoop_similarity.py --verify` checks actual Hadoop execution; the full reproduction command checks numerical results and song labels against the recorded Hadoop baseline.
