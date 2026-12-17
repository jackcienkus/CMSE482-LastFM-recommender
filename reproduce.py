"""Evaluate Taste Profile listening data with Last.fm tags using Hadoop. Run: python reproduce.py --check"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SAMPLE_SIZE = 2_000
MIN_SONGS = 8
NEIGHBORS = 30
TOP_N = 10
RESAMPLES = 2_000
TAG_WEIGHT = 0.20


def open_text(directory, name):
    """Read a published plain-text file or its losslessly gzip-compressed copy."""
    path = directory / name
    if path.is_file():
        return path.open("rt", encoding="utf-8", newline="")
    compressed = directory / (name + ".gz")
    if compressed.is_file():
        return gzip.open(compressed, "rt", encoding="utf-8", newline="")
    raise FileNotFoundError(f"Expected {path} or {compressed}")


def triplet_reader(stream):
    """Resolve CSV columns once instead of building a dict for every play row."""
    reader = csv.reader(stream)
    header = next(reader, [])
    required = ("user_id", "song_id", "listen_count")
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f"Listening CSV is missing columns: {', '.join(sorted(missing))}")
    return reader, tuple(header.index(name) for name in required)


def read_catalog(directory):
    tags = defaultdict(set)
    with tarfile.open(directory / "id_lists_lastfm.tar.gz", "r:gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".txt"):
                tag = Path(member.name).stem.removeprefix("id_list_")
                for line in archive.extractfile(member):
                    tags[line.decode("utf-8").strip()].add(tag)

    with open_text(directory, "triplets_file.csv") as stream:
        reader, (_, song_column, _) = triplet_reader(stream)
        observations = Counter(row[song_column] for row in reader if row)
    with open_text(directory, "sid_mismatches.txt") as stream:
        flagged = set(re.findall(r"\bSO[A-Z0-9]{16}\b", stream.read()))

    tracks_by_song = defaultdict(list)
    with open_text(directory, "unique_tracks.txt") as stream:
        for line in stream:
            track, song, artist, title = line.rstrip("\r\n").split("<SEP>", 3)
            if song in observations:
                tracks_by_song[song].append((track, artist, title))

    catalog = {}
    excluded_flagged = 0
    for song, tracks in tracks_by_song.items():
        if len(tracks) != 1:
            continue
        track, artist, title = tracks[0]
        if track not in tags:
            continue
        if song in flagged:
            excluded_flagged += 1
            continue
        catalog[song] = {"artist": artist, "title": title, "tags": sorted(tags[track])}

    stats = {
        "raw_pairs": observations.total(), "raw_songs": len(observations),
        "raw_tracks": len(tags), "raw_tags_total": sum(map(len, tags.values())),
        "tagtypes": len(set().union(*tags.values())),
        "cross_songs": len(tracks_by_song), "raw_bad": len(flagged),
        "ambiguous": sum(len(tracks) > 1 for tracks in tracks_by_song.values()),
        "single_track_tagged": len(catalog) + excluded_flagged,
        "excluded_flagged": excluded_flagged, "joined": len(catalog),
    }
    return catalog, stats


def sha256_key(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def make_split(directory, songs):
    column = {song: i for i, song in enumerate(songs)}
    histories = defaultdict(dict)
    with open_text(directory, "triplets_file.csv") as stream:
        reader, (user_column, song_column, count_column) = triplet_reader(stream)
        for row in reader:
            if not row:
                continue
            song = row[song_column]
            if song in column:
                history = histories[row[user_column]]
                plays = int(row[count_column])
                if plays < 1 or song in history:
                    raise ValueError(f"Invalid count or duplicate listener-song pair: {row}")
                history[song] = plays

    eligible = [user for user, history in histories.items() if len(history) >= MIN_SONGS]
    if len(eligible) < SAMPLE_SIZE:
        raise ValueError(f"Only {len(eligible)} eligible listeners; the report uses {SAMPLE_SIZE}.")
    by_hash = sorted(eligible, key=lambda user: sha256_key("CSE482|" + user))
    users = sorted(by_hash[:SAMPLE_SIZE])  # Ascending user IDs also resolve similarity ties.
    counts = np.zeros((len(users), len(songs)), dtype=np.int32)
    test = np.zeros(counts.shape, dtype=bool)
    for i, user in enumerate(users):
        history = histories[user]
        for song, plays in history.items():
            counts[i, column[song]] = plays
        ordered = sorted(history, key=lambda song: sha256_key(f"482-test|{user}|{song}"))
        held_out = ordered[:len(history) // 5]
        test[i, [column[song] for song in held_out]] = True
    train = counts.copy()
    train[test] = 0
    stats = {
        "joined_pairs": sum(map(len, histories.values())), "joined_users": len(histories),
        "eligible": len(eligible),
    }
    return counts, train, test, stats


def catalog_summary(catalog, songs, counts, train, test):
    observed = counts > 0
    history_sizes = observed.sum(axis=1)
    listeners_per_song = observed.sum(axis=0)
    tag_counts = Counter(tag for song in songs for tag in catalog[song]["tags"])
    most_heard = np.argsort(-listeners_per_song, kind="stable")[:5]
    head_size = math.ceil(len(songs) / 10)
    n_users, n_songs = counts.shape
    return {
        "users": n_users, "songs": n_songs, "cohort_pairs": int(observed.sum()),
        "plays": int(counts.sum()), "train_pairs": int(np.count_nonzero(train)),
        "test_pairs": int(test.sum()), "median_history": float(np.median(history_sizes)),
        "p90_history": float(np.percentile(history_sizes, 90)), "max_history": int(max(history_sizes)),
        "quant": np.percentile(history_sizes, [0, 25, 50, 75, 90, 100]).tolist(),
        "density": float(observed.mean()), "median_plays": float(np.median(counts[observed])),
        "one_plays": float((counts == 1).sum() / observed.sum()),
        "n_train_songs": int(train.any(axis=0).sum()), "n_sample_songs": int(observed.any(axis=0).sum()),
        "cold_test": int(test[:, ~train.any(axis=0)].sum()),
        "top10n": head_size,
        "top10share": float(np.sort(listeners_per_song)[-head_size:].sum() / observed.sum()),
        "catalog_tag_counts": tag_counts.most_common(7), "num_tags": len(tag_counts),
        "topsongs": [([catalog[songs[i]]["artist"], catalog[songs[i]]["title"]],
                      int(listeners_per_song[i])) for i in most_heard],
        "n_user_pairs": math.comb(n_users, 2), "n_item_pairs": math.comb(n_songs, 2),
    }


def cosine_similarity(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    unit_rows = rows / np.where(lengths == 0, 1, lengths)
    return np.clip(unit_rows @ unit_rows.T, 0, 1)


def neighbor_weights(similarity):
    """Keep the 30 highest-similarity other rows and normalize their weights."""
    count = min(NEIGHBORS, max(0, len(similarity) - 1))
    if count == 0:
        return np.zeros_like(similarity)
    scores = similarity.copy()
    np.fill_diagonal(scores, -np.inf)
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :count]
    weights = np.zeros_like(scores)
    np.put_along_axis(weights, indices, np.take_along_axis(scores, indices, axis=1), axis=1)
    totals = weights.sum(axis=1, keepdims=True)
    np.divide(weights, np.where(totals == 0, 1, totals), out=weights)
    return weights


def tag_similarity(catalog, songs, train, similarity_fn=None):
    if similarity_fn is None:
        from hadoop_similarity import compute_similarity
        similarity_fn = compute_similarity
    vocabulary = sorted({tag for song in songs for tag in catalog[song]["tags"]})
    binary = np.array([[tag in catalog[song]["tags"] for tag in vocabulary]
                       for song in songs], dtype=np.float64)
    training_songs = binary[train.any(axis=0)]
    idf = 1 + np.log((1 + len(training_songs)) / (1 + training_songs.sum(axis=0)))
    return similarity_fn(binary * idf)


def model_scores(log_plays, popularity, item_similarity, tags, similarity_fn=None):
    """Yield one user-by-candidate score matrix at a time."""
    if similarity_fn is None:
        from hadoop_similarity import compute_similarity
        similarity_fn = compute_similarity
    yield "Popularity", np.broadcast_to(popularity, log_plays.shape)
    user_similarity = similarity_fn(log_plays)
    yield "User neighbors", neighbor_weights(user_similarity) @ log_plays
    del user_similarity
    yield "Item neighbors", log_plays @ neighbor_weights(item_similarity).T
    blended = (1 - TAG_WEIGHT) * item_similarity + TAG_WEIGHT * tags
    yield "Items + Last.fm tags", log_plays @ neighbor_weights(blended).T


def evaluate(scores, train, test, popularity):
    n_users, n_songs = train.shape
    if n_users == 0 or n_songs == 0:
        raise ValueError("Evaluation needs at least one listener and one song.")
    discounts = 1 / np.log2(np.arange(2, TOP_N + 2))
    shown = set()
    hits = np.zeros(n_users, dtype=int)
    ndcg = np.zeros(n_users)
    relevant_counts = test.sum(axis=1)
    if np.any(relevant_counts == 0):
        raise ValueError("Each evaluated listener needs at least one held-out song.")
    ideal = np.cumsum(discounts)[np.minimum(TOP_N, relevant_counts) - 1]
    for i in range(n_users):
        unseen = np.flatnonzero(train[i] == 0)
        # The last key is primary. Song columns follow ascending song ID.
        order = np.lexsort((unseen, -popularity[unseen], -scores[i, unseen]))
        top = unseen[order[:TOP_N]]
        shown.update(top)
        relevant = test[i, top]
        hits[i] = relevant.sum()
        ndcg[i] = (relevant @ discounts[:len(top)]) / ideal[i]
    recalls = hits / relevant_counts
    summary = {
        "recall": float(recalls.mean()), "ndcg": float(ndcg.mean()),
        "hits": int(hits.sum()), "shown": len(shown), "coverage": len(shown) / n_songs,
        "precision": float((hits / TOP_N).mean()), "hit": float((hits > 0).mean()),
    }
    return summary, recalls


def paired_differences(recalls):
    comparisons = [
        ("User neighbors", "Popularity"), ("Item neighbors", "Popularity"),
        ("Item neighbors", "User neighbors"), ("Items + Last.fm tags", "Item neighbors"),
    ]
    differences = [recalls[first] - recalls[second] for first, second in comparisons]
    n_users = len(differences[0])
    means = np.empty((len(comparisons), RESAMPLES))
    # Draw each shared sample once. Batches bound temporary memory for larger cohorts.
    rng = np.random.default_rng(482)
    for start in range(0, RESAMPLES, 128):
        stop = min(start + 128, RESAMPLES)
        sample = rng.integers(0, n_users, size=(stop - start, n_users))
        for i, delta in enumerate(differences):
            means[i, start:stop] = delta[sample].mean(axis=1)
    result = {}
    for i, (first, second) in enumerate(comparisons):
        low, high = np.quantile(means[i], [0.025, 0.975])
        result[f"{first} vs {second}"] = [float(differences[i].mean()), float(low), float(high)]
    return result


def song_example(catalog, songs, popularity, similarity, train):
    def label(index):
        row = catalog[songs[index]]
        return [row["artist"], row["title"]]

    anchor = int(np.argmax(popularity))
    order = np.argsort(-similarity[anchor], kind="stable")
    nearest = order[order != anchor][:3]
    neighbors = []
    for j in nearest:
        shared = np.count_nonzero((train[:, anchor] > 0) & (train[:, j] > 0))
        neighbors.append([label(j), float(similarity[anchor, j]), int(shared)])
    return {"anchor": label(anchor), "listeners": int(popularity[anchor]), "neighbors": neighbors}


def analyze(directory, use_hadoop=True, *, evidence_dir=None):
    """Evaluate with genuine Hadoop; the legacy flag cannot disable this requirement."""
    if not use_hadoop:
        raise ValueError("Project A analysis requires Hadoop; use_hadoop=False is no longer supported.")
    from functools import partial
    from hadoop_similarity import compute_similarity
    similarity_fn = partial(compute_similarity, evidence_dir=evidence_dir)
    print("Reading Taste Profile plays, Last.fm tags, track mappings, and flagged matches...", flush=True)
    catalog, stats = read_catalog(directory)
    songs = sorted(catalog)
    counts, train, test, joined = make_split(directory, songs)
    stats.update(joined)
    stats.update(catalog_summary(catalog, songs, counts, train, test))
    print(f"{len(train):,} listeners, {len(songs):,} songs, {test.sum():,} held-out pairs.")

    print("Computing user, item, and tag similarities with Hadoop Streaming...", flush=True)

    log_plays = np.log1p(train)
    popularity = (train > 0).sum(axis=0)
    item_similarity = similarity_fn(log_plays.T)
    tags = tag_similarity(catalog, songs, train, similarity_fn=similarity_fn)
    metrics, recalls = {}, {}
    for name, scores in model_scores(log_plays, popularity, item_similarity, tags, similarity_fn=similarity_fn):
        metrics[name], recalls[name] = evaluate(scores, train, test, popularity)
    return {
        "info": stats, "models": metrics, "diffs": paired_differences(recalls),
        "example": song_example(catalog, songs, popularity, item_similarity, train),
    }


def compare(actual, expected, key="results"):
    """Compare independently computed values with the recorded Hadoop baseline."""
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f"Different fields at {key}: {set(actual) ^ set(expected)}")
        for field, value in expected.items():
            compare(actual[field], value, f"{key}.{field}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Different list lengths at {key}")
        for i, (left, right) in enumerate(zip(actual, expected)):
            compare(left, right, f"{key}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{key}: calculated {actual}, reference {expected}")
    elif actual != expected:
        raise ValueError(f"{key}: calculated {actual!r}, reference {expected!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--check", action="store_true", help="Compare with the recorded Hadoop baseline.")
    parser.add_argument("--use-hadoop", action="store_true",
                        help="Compatibility flag: Hadoop is always required.")
    parser.add_argument("--hadoop-evidence-dir", type=Path,
                        help="Save Hadoop commands and logs here (default: OUT_DIR/hadoop-evidence).")
    args = parser.parse_args()
    result = analyze(args.data_dir, evidence_dir=args.hadoop_evidence_dir or args.out_dir / "hadoop-evidence")
    if args.check:
        reference = json.loads((HERE / "reference_results.json").read_text(encoding="utf-8"))
        compare(result, reference)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{'Method':24} {'Recall@10':>10} {'NDCG@10':>10} {'Hits':>6} {'Songs shown':>12}")
    with (args.out_dir / "model_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "recall_at_10", "ndcg_at_10", "hits", "distinct_songs_shown"])
        for name, m in result["models"].items():
            writer.writerow([name, m["recall"], m["ndcg"], m["hits"], m["shown"]])
            print(f"{name:24} {m['recall']:10.4f} {m['ndcg']:10.4f} {m['hits']:6d} {m['shown']:12d}")
    from figures import write_figures
    write_figures(result, args.out_dir)
    if args.check:
        print("\nPASS: all numerical results and song labels match the recorded Hadoop baseline.")
    print(f"Results and figures: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
