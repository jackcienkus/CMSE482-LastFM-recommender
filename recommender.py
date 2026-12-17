"""Personalized user-based, item-based, and tag-hybrid recommendations for the WebUI."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

import reproduce


NEIGHBORS = 30
METHODS = ("hybrid", "item", "user")


def plays_to_rating(plays):
    """Map Taste Profile play counts onto a 1-5 rating scale."""
    if plays <= 1:
        return 2
    if plays == 2:
        return 3
    if plays <= 4:
        return 4
    return 5


class RecommenderEngine:
    """Lazy-loading collaborative filtering and user-similarity engine."""

    def __init__(self, data_dir, cache_path=None):
        self.data_dir = Path(data_dir).resolve()
        self.cache_path = Path(cache_path).resolve() if cache_path else None
        self._lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._profile_similarities = OrderedDict()
        self._similarity_fn = None
        self._cross_similarity_fn = None
        self._ready = False
        self.catalog = {}
        self.songs = []
        self.song_index = {}
        self.users = []
        self.counts = np.zeros((0, 0), dtype=np.int32)
        self.log_plays = np.zeros((0, 0), dtype=np.float64)
        self.user_norms = np.zeros(0, dtype=np.float64)
        self.neighbor_ratings = np.zeros((0, 0), dtype=np.float64)
        self.popularity = np.zeros(0, dtype=np.int32)
        self.item_similarity = np.zeros((0, 0), dtype=np.float64)
        self.hybrid_similarity = np.zeros((0, 0), dtype=np.float64)
        self._sample_ids = []

    @classmethod
    def from_cohort(cls, catalog, songs, users, counts, *, similarity_fn=None):
        """Construct an in-memory engine; tests may explicitly inject a numerical oracle."""
        engine = cls(reproduce.HERE / "data")
        if similarity_fn is not None:
            engine._similarity_fn = similarity_fn
            engine._cross_similarity_fn = lambda queries, refs: similarity_fn(
                np.vstack((queries, refs))
            )[:len(queries), len(queries):]
        engine._init_matrices(catalog, list(songs), list(users), np.asarray(counts, dtype=np.int32))
        engine._ready = True
        return engine

    def _similarity(self, rows):
        if self._similarity_fn is not None:
            return self._similarity_fn(rows)
        from hadoop_similarity import compute_similarity
        return compute_similarity(rows)

    def _cross_similarity(self, queries, references):
        if self._cross_similarity_fn is not None:
            return self._cross_similarity_fn(queries, references)
        from hadoop_similarity import compute_cross_similarity
        return compute_cross_similarity(queries, references)

    def _data_fingerprint(self):
        """Invalidate persisted Hadoop matrices if any packaged input changes."""
        digest = hashlib.sha256()
        for name in ("triplets_file.csv", "unique_tracks.txt", "sid_mismatches.txt", "id_lists_lastfm.tar.gz"):
            path = self.data_dir / name
            if not path.is_file():
                path = self.data_dir / (name + ".gz")
            digest.update(name.encode("utf-8"))
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        return digest.hexdigest()

    def _init_matrices(self, catalog, songs, users, counts, item_similarity=None, tag_similarity=None):
        self.catalog = catalog
        self.songs = songs
        self.song_index = {song: i for i, song in enumerate(songs)}
        self.users = users
        self.counts = counts
        self.popularity = (counts > 0).sum(axis=0)
        self.log_plays = np.log1p(counts)
        self.user_norms = np.linalg.norm(self.log_plays, axis=1)
        self.neighbor_ratings = np.where(
            counts > 0,
            np.clip(2.0 + np.log2(np.maximum(counts, 1)), 2.0, 5.0),
            0.0,
        )
        self.item_similarity = self._similarity(self.log_plays.T) if item_similarity is None else item_similarity
        if songs and catalog:
            tags = reproduce.tag_similarity(catalog, songs, counts, similarity_fn=self._similarity) if tag_similarity is None else tag_similarity
            self.tag_similarity = tags
            self.hybrid_similarity = (1.0 - reproduce.TAG_WEIGHT) * self.item_similarity + reproduce.TAG_WEIGHT * tags
        else:
            self.hybrid_similarity = self.item_similarity.copy()

        # Select up to 5 diverse mid-sized sample listeners for quick demo loading.
        sizes = (counts > 0).sum(axis=1)
        candidates = [i for i, size in enumerate(sizes) if 10 <= size <= 18]
        if not candidates:
            candidates = [i for i, size in enumerate(sizes) if size > 0]
        if candidates:
            step = max(1, len(candidates) // 5)
            self._sample_ids = [users[candidates[idx]] for idx in range(0, len(candidates), step)][:5]
        else:
            self._sample_ids = []

    def _load_or_build(self):
        fingerprint = self._data_fingerprint()
        if self.cache_path is not None:
            meta_path = self.cache_path.with_suffix(".json")
            if self.cache_path.is_file() and meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (meta.get("data_dir") == str(self.data_dir)
                            and meta.get("similarity_backend") == "hadoop-streaming-v1"
                            and meta.get("input_sha256") == fingerprint):
                        with np.load(self.cache_path, allow_pickle=False) as archive:
                            counts = archive["counts"]
                            item_similarity, tags = archive["item_similarity"], archive["tag_similarity"]
                        shape = (len(meta["songs"]), len(meta["songs"]))
                        if any(matrix.shape != shape or not np.isfinite(matrix).all()
                               for matrix in (item_similarity, tags)):
                            raise ValueError("Invalid cached similarity matrices")
                        self._init_matrices(meta["catalog"], meta["songs"], meta["users"], counts, item_similarity, tags)
                        self._ready = True
                        return
                except (OSError, ValueError, KeyError):
                    pass

        catalog, _ = reproduce.read_catalog(self.data_dir)
        songs = sorted(catalog)
        counts, _, _, _ = reproduce.make_split(self.data_dir, songs)
        column = {song: i for i, song in enumerate(songs)}
        # Recover the exact sorted cohort user IDs matching reproduce.make_split.
        histories = {}
        with reproduce.open_text(self.data_dir, "triplets_file.csv") as stream:
            reader, (user_column, song_column, _) = reproduce.triplet_reader(stream)
            for row in reader:
                if row and row[song_column] in column:
                    histories.setdefault(row[user_column], set()).add(row[song_column])
        eligible = [u for u, items in histories.items() if len(items) >= reproduce.MIN_SONGS]
        by_hash = sorted(eligible, key=lambda u: reproduce.sha256_key("CSE482|" + u))
        users = sorted(by_hash[:reproduce.SAMPLE_SIZE])

        self._init_matrices(catalog, songs, users, counts)
        if self.cache_path is not None:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                meta_path = self.cache_path.with_suffix(".json")
                meta_path.write_text(
                    json.dumps({"data_dir": str(self.data_dir), "songs": songs, "users": users, "catalog": catalog,
                                "input_sha256": fingerprint, "similarity_backend": "hadoop-streaming-v1"}),
                    encoding="utf-8",
                )
                np.savez_compressed(self.cache_path, counts=counts,
                                    item_similarity=self.item_similarity, tag_similarity=self.tag_similarity)
            except OSError:
                pass
        self._ready = True

    def ensure_ready(self):
        if self._ready:
            return
        with self._lock:
            if not self._ready:
                self._load_or_build()

    def has_song(self, song_id):
        self.ensure_ready()
        return song_id in self.song_index

    def catalog_entries(self):
        self.ensure_ready()
        order = np.argsort(-self.popularity, kind="stable")
        return [
            {
                "song_id": self.songs[i],
                "artist": self.catalog[self.songs[i]]["artist"],
                "title": self.catalog[self.songs[i]]["title"],
                "tags": self.catalog[self.songs[i]]["tags"][:5],
            }
            for i in order
        ]

    def sample_profiles(self):
        self.ensure_ready()
        user_lookup = {user_id: i for i, user_id in enumerate(self.users)}
        profiles = []
        for idx, listener_id in enumerate(self._sample_ids, start=1):
            row = self.counts[user_lookup[listener_id]]
            nz = np.flatnonzero(row)
            top_song = self.catalog[self.songs[int(nz[np.argmax(row[nz])])]]
            profiles.append({
                "listener_id": listener_id,
                "label": f"Sample listener {idx} ({len(nz)} songs, e.g. {top_song['artist']} — {top_song['title']})",
                "song_count": int(len(nz)),
            })
        return profiles

    def listener_ratings(self, listener_id=None):
        self.ensure_ready()
        if not self._sample_ids:
            raise ValueError("No sample listeners are available in this dataset.")
        target = listener_id or self._sample_ids[0]
        try:
            row_idx = self.users.index(target)
        except ValueError as error:
            raise ValueError("Unknown sample listener.") from error
        row = self.counts[row_idx]
        return [
            (self.songs[col], plays_to_rating(int(row[col])))
            for col in np.flatnonzero(row)
        ]

    def _vector_from_ratings(self, ratings_map):
        vector = np.zeros(len(self.songs), dtype=np.float64)
        for song_id, rating in ratings_map.items():
            idx = self.song_index.get(song_id)
            if idx is not None:
                vector[idx] = float(rating)
        return vector

    def _song_label(self, song_idx):
        meta = self.catalog[self.songs[song_idx]]
        return f"{meta['artist']} — {meta['title']}"

    def _listener_similarities(self, user_vector, local_listeners):
        """Run new rating snapshots through Hadoop; reuse results across method switches."""
        digest = hashlib.sha256(user_vector.tobytes())
        digest.update(json.dumps([name for name, _ in local_listeners]).encode("utf-8"))
        for _, vector in local_listeners:
            digest.update(vector.tobytes())
        key = digest.digest()
        with self._profile_lock:
            if key in self._profile_similarities:
                self._profile_similarities.move_to_end(key)
                return self._profile_similarities[key]
            references = self.log_plays
            if local_listeners:
                references = np.vstack((references, *(vector for _, vector in local_listeners)))
            similarities = self._cross_similarity(user_vector[np.newaxis, :], references)[0]
            self._profile_similarities[key] = similarities
            if len(self._profile_similarities) > 64:
                self._profile_similarities.popitem(last=False)
            return similarities

    def profile(self, username, user_ratings, other_user_ratings, method="hybrid", limit=10):
        self.ensure_ready()
        if method not in METHODS:
            raise ValueError(f"Unsupported recommendation method: {method}")

        ratings_map = {item["song_id"]: item["rating"] for item in user_ratings if item["song_id"] in self.song_index}
        rated_items = []
        for item in user_ratings:
            meta = self.catalog.get(item["song_id"])
            if meta is None:
                continue
            rated_items.append({
                "song_id": item["song_id"],
                "artist": meta["artist"],
                "title": meta["title"],
                "tags": meta["tags"][:4],
                "rating": item["rating"],
                "updated_at": item["updated_at"],
            })

        u = self._vector_from_ratings(ratings_map)
        u_norm = float(np.linalg.norm(u))
        if u_norm == 0.0:
            return {
                "method": method,
                "ratings": rated_items,
                "recommendations": [],
                "similar_users": [],
            }

        rated_mask = u > 0
        rated_indices = np.flatnonzero(rated_mask)

        # Hadoop computes the active user's cosine similarities to both populations.
        username_key = username.strip().lower()
        local_listeners = [
            (name, self._vector_from_ratings(ratings))
            for name, ratings in sorted(other_user_ratings.items())
            if name.strip().lower() != username_key
        ]
        similarities = self._listener_similarities(u, local_listeners)
        cohort_sims = similarities[:len(self.users)]

        neighbor_candidates = []
        for idx in np.flatnonzero(cohort_sims > 0):
            shared = int(np.count_nonzero(self.counts[idx, rated_indices] > 0))
            top_indices = np.argsort(-self.counts[idx], kind="stable")
            top_songs = [self._song_label(int(j)) for j in top_indices[:3] if self.counts[idx, j] > 0]
            neighbor_candidates.append({
                "user_id": self.users[idx],
                "display_name": f"Taste Profile {self.users[idx][:8]}",
                "source": "Taste Profile cohort",
                "similarity": float(cohort_sims[idx]),
                "shared_songs": shared,
                "top_songs": top_songs,
                "_vector": self.neighbor_ratings[idx],
            })

        # Compare against other signed-up WebUI accounts.
        for local_index, (other_name, other_vec) in enumerate(local_listeners):
            sim = float(similarities[len(self.users) + local_index])
            if sim <= 0.0:
                continue
            shared = int(np.count_nonzero(other_vec[rated_indices] > 0))
            top_indices = np.argsort(-other_vec, kind="stable")
            top_songs = [self._song_label(int(j)) for j in top_indices[:3] if other_vec[j] > 0]
            neighbor_candidates.append({
                "user_id": other_name,
                "display_name": other_name,
                "source": "WebUI account",
                "similarity": sim,
                "shared_songs": shared,
                "top_songs": top_songs,
                "_vector": other_vec,
            })

        neighbor_candidates.sort(key=lambda item: (-item["similarity"], -item["shared_songs"], item["user_id"]))
        similar_users = [
            {k: v for k, v in item.items() if k != "_vector"}
            for item in neighbor_candidates[:limit]
        ]

        # Recommend unrated items.
        unrated_indices = np.flatnonzero(~rated_mask)
        rec_rows = []
        if method in ("item", "hybrid"):
            sim_matrix = self.hybrid_similarity if method == "hybrid" else self.item_similarity
            rated_values = u[rated_indices]
            for song_idx in unrated_indices:
                sims = sim_matrix[song_idx, rated_indices]
                pos = np.flatnonzero(sims > 0)
                if len(pos) == 0:
                    continue
                if len(pos) > NEIGHBORS:
                    top_k = pos[np.argsort(-sims[pos], kind="stable")[:NEIGHBORS]]
                else:
                    top_k = pos
                weights = sims[top_k]
                weight_sum = float(weights.sum())
                if weight_sum <= 0.0:
                    continue
                weighted_sum = float(np.dot(weights, rated_values[top_k]))
                estimated = weighted_sum / weight_sum
                rank_score = weighted_sum / (weight_sum + 0.5)
                rec_rows.append((rank_score, estimated, int(self.popularity[song_idx]), int(song_idx), weight_sum))
        else:
            top_neighbors = neighbor_candidates[:NEIGHBORS]
            if top_neighbors:
                weights = np.array([item["similarity"] for item in top_neighbors], dtype=np.float64)
                vectors = np.stack([item["_vector"] for item in top_neighbors], axis=0)
                for song_idx in unrated_indices:
                    col = vectors[:, song_idx]
                    pos = np.flatnonzero(col > 0)
                    if len(pos) == 0:
                        continue
                    w = weights[pos]
                    weight_sum = float(w.sum())
                    if weight_sum <= 0.0:
                        continue
                    weighted_sum = float(np.dot(w, col[pos]))
                    estimated = weighted_sum / weight_sum
                    rank_score = weighted_sum / (weight_sum + 0.25)
                    rec_rows.append((rank_score, estimated, int(self.popularity[song_idx]), int(song_idx), weight_sum))

        rec_rows.sort(key=lambda row: (-row[0], -row[1], -row[2], self.songs[row[3]]))
        recommendations = []
        for _, estimated, _, song_idx, support in rec_rows[:limit]:
            song_id = self.songs[song_idx]
            meta = self.catalog[song_id]
            recommendations.append({
                "song_id": song_id,
                "artist": meta["artist"],
                "title": meta["title"],
                "tags": meta["tags"][:4],
                "estimated_rating": round(float(np.clip(estimated, 1.0, 5.0)), 2),
                "support": round(support, 3),
            })

        return {
            "method": method,
            "ratings": rated_items,
            "recommendations": recommendations,
            "similar_users": similar_users,
        }
