"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("en-US");
let pollTimer;
let displayedResult;
let requestPending = false;
let authPending = false;
let profilePending = false;
let registerMode = false;
let signedInUser = null;
let catalogSongs = [];
let catalogLoaded = false;

function cell(value, tag = "td") {
  const element = document.createElement(tag);
  element.textContent = value;
  if (tag === "th") element.scope = "row";
  return element;
}

function tableRows(id, rows) {
  byId(id).replaceChildren(...rows.map((values) => {
    const row = document.createElement("tr");
    values.forEach((value, index) => row.append(cell(value, index === 0 ? "th" : "td")));
    return row;
  }));
}

function signed(value) {
  return `${value > 0 ? "+" : ""}${(value * 100).toFixed(2)}`;
}

function renderReport(result) {
  const { info, models, diffs, example } = result;
  byId("users").textContent = number.format(info.users);
  byId("songs").textContent = number.format(info.songs);
  byId("training").textContent = number.format(info.train_pairs);
  byId("held-out").textContent = number.format(info.test_pairs);
  const entries = Object.entries(models);
  tableRows("model-rows", entries.map(([name, model]) => [
    name, model.recall.toFixed(4), model.ndcg.toFixed(4),
    number.format(model.hits), number.format(model.shown),
  ]));
  for (const [index, metric] of [[1, "recall"], [2, "ndcg"]]) {
    const best = Math.max(...entries.map(([, model]) => model[metric]));
    entries.forEach(([, model], row) => {
      if (model[metric] === best) byId("model-rows").children[row].children[index].classList.add("best");
    });
  }
  tableRows("comparison-rows", Object.entries(diffs).map(([name, [mean, low, high]]) => [
    name, signed(mean), `${signed(low)} to ${signed(high)}`,
  ]));
  byId("anchor").textContent = `Closest songs to “${example.anchor[1]}” by ${example.anchor[0]}, heard by ${number.format(example.listeners)} training listeners.`;
  tableRows("neighbor-rows", example.neighbors.map(([[artist, title], similarity, shared]) => [
    title, artist, similarity.toFixed(4), number.format(shared),
  ]));
  byId("study-summary").textContent = `The study begins with ${number.format(info.raw_pairs)} Taste Profile listening records. After matching tracks, removing ambiguous or flagged matches, and retaining tracks with Last.fm tags, ${number.format(info.joined)} songs remain. The analysis selects ${number.format(info.users)} eligible listeners and holds out one fifth of each listener’s songs, rounded down.`;
}

function clearReportView() {
  clearTimeout(pollTimer);
  displayedResult = undefined;
  byId("report").hidden = true;
  byId("report").setAttribute("aria-busy", "false");
  byId("empty").hidden = true;
  byId("model-rows").replaceChildren();
  byId("comparison-rows").replaceChildren();
  byId("neighbor-rows").replaceChildren();
  byId("verification").textContent = "";
}

function setProfileError(message = "") {
  const element = byId("profile-error");
  element.textContent = message;
  element.hidden = !message;
}

function clearProfileView() {
  catalogLoaded = false;
  catalogSongs = [];
  profilePending = false;
  byId("personal-panel").hidden = true;
  byId("song-filter").value = "";
  byId("song-select").replaceChildren();
  byId("sample-select").replaceChildren();
  byId("sample-select").disabled = true;
  byId("load-sample").disabled = true;
  byId("save-rating").disabled = true;
  byId("rated-rows").replaceChildren();
  byId("rec-rows").replaceChildren();
  byId("similar-user-rows").replaceChildren();
  byId("rated-scroll").hidden = true;
  byId("rec-scroll").hidden = true;
  byId("users-scroll").hidden = true;
  byId("rated-empty").hidden = false;
  byId("rec-empty").hidden = false;
  byId("users-empty").hidden = false;
  setProfileError("");
}

function populateSongOptions(filterText = "") {
  const query = filterText.trim().toLowerCase();
  const select = byId("song-select");
  const previous = select.value;
  const matches = query
    ? catalogSongs.filter((song) =>
        `${song.title} ${song.artist} ${song.tags.join(" ")}`.toLowerCase().includes(query))
    : catalogSongs;
  const options = matches.slice(0, 250).map((song) => {
    const option = document.createElement("option");
    option.value = song.song_id;
    option.textContent = `${song.title} — ${song.artist}`;
    return option;
  });
  select.replaceChildren(...options);
  if (previous && matches.some((song) => song.song_id === previous)) {
    select.value = previous;
  }
  byId("save-rating").disabled = options.length === 0 || profilePending;
}

function actionCell(label, onClick) {
  const td = document.createElement("td");
  const button = document.createElement("button");
  button.type = "button";
  button.className = "secondary compact";
  button.textContent = label;
  button.addEventListener("click", onClick);
  td.append(button);
  return td;
}

function renderProfile(profile) {
  setProfileError("");
  byId("rec-method").value = profile.method;

  const rated = profile.ratings || [];
  byId("rated-empty").hidden = rated.length > 0;
  byId("rated-scroll").hidden = rated.length === 0;
  byId("rated-rows").replaceChildren(...rated.map((item) => {
    const row = document.createElement("tr");
    const tagsCell = cell(item.tags.join(", ") || "—");
    tagsCell.className = "wrap-cell";
    row.append(
      cell(item.title, "th"),
      cell(item.artist),
      tagsCell,
      cell(`${item.rating} / 5`),
      actionCell("Remove", () => removeRating(item.song_id)),
    );
    return row;
  }));

  const recs = profile.recommendations || [];
  byId("rec-empty").hidden = recs.length > 0;
  byId("rec-scroll").hidden = recs.length === 0;
  byId("rec-rows").replaceChildren(...recs.map((item) => {
    const row = document.createElement("tr");
    const tagsCell = cell(item.tags.join(", ") || "—");
    tagsCell.className = "wrap-cell";
    row.append(
      cell(item.title, "th"),
      cell(item.artist),
      tagsCell,
      cell(`${item.estimated_rating.toFixed(2)} / 5`),
      actionCell("Rate 5 / 5", () => saveRating(item.song_id, 5)),
    );
    return row;
  }));

  const similar = profile.similar_users || [];
  byId("users-empty").hidden = similar.length > 0;
  byId("users-scroll").hidden = similar.length === 0;
  byId("similar-user-rows").replaceChildren(...similar.map((item) => {
    const row = document.createElement("tr");
    const tracksCell = cell(item.top_songs.join("; ") || "—");
    tracksCell.className = "wrap-cell";
    row.append(
      cell(item.display_name, "th"),
      cell(item.source),
      cell(item.similarity.toFixed(4)),
      cell(number.format(item.shared_songs)),
      tracksCell,
    );
    return row;
  }));
}

function setAuthError(message = "") {
  const element = byId("auth-error");
  element.textContent = message;
  element.hidden = !message;
}

function setAuthMode(creating) {
  registerMode = creating;
  const password = byId("password");
  const confirm = byId("confirm-password");
  setAuthError("");
  confirm.value = "";
  byId("auth-heading").textContent = creating ? "Create account" : "Log in";
  byId("auth-description").textContent = creating
    ? "Create a local account to view results and run the analysis."
    : "Log in to view results and run the analysis.";
  password.autocomplete = creating ? "new-password" : "current-password";
  if (creating) {
    password.setAttribute("minlength", "12");
    confirm.setAttribute("minlength", "12");
  } else {
    password.removeAttribute("minlength");
    confirm.removeAttribute("minlength");
  }
  byId("password-help").hidden = !creating;
  byId("confirm-field").hidden = !creating;
  confirm.disabled = !creating;
  confirm.required = creating;
  byId("auth-submit").textContent = creating ? "Create account" : "Log in";
  byId("auth-switch-label").textContent = creating ? "Already have an account?" : "New here?";
  byId("auth-toggle").textContent = creating ? "Log in" : "Create an account";
}

function setAuthBusy(busy) {
  authPending = busy;
  byId("auth-submit").disabled = busy;
  byId("auth-toggle").disabled = busy;
  byId("auth-submit").textContent = busy
    ? (registerMode ? "Creating account…" : "Logging in…")
    : (registerMode ? "Create account" : "Log in");
}

function showSignedOut(errorMessage = "", { focusUsername = false } = {}) {
  signedInUser = null;
  requestPending = false;
  clearReportView();
  clearProfileView();
  byId("account-controls").hidden = true;
  byId("account-name").textContent = "";
  byId("run").disabled = true;
  byId("logout").disabled = false;
  byId("status-panel").hidden = true;
  byId("auth-panel").hidden = false;
  setAuthMode(false);
  setAuthBusy(false);
  setAuthError(errorMessage);
  if (focusUsername) byId("username").focus();
}

function showSignedIn(username) {
  signedInUser = username;
  byId("auth-panel").hidden = true;
  setAuthError("");
  byId("password").value = "";
  byId("confirm-password").value = "";
  byId("account-name").textContent = username;
  byId("account-controls").hidden = false;
  byId("logout").disabled = false;
  byId("personal-panel").hidden = false;
  byId("status-panel").hidden = false;
  byId("status-panel").dataset.error = "false";
  byId("status-title").textContent = "Loading status…";
  byId("status-message").textContent = "Fetching the latest analysis state.";
  byId("retry").hidden = true;
}

function render(state) {
  const running = state.status === "running";
  const failed = state.status === "error";
  const result = state.result;
  byId("status-panel").hidden = false;
  byId("run").disabled = running || requestPending;
  byId("run").textContent = running ? "Analysis running…" : "Run analysis";
  byId("retry").hidden = true;
  byId("status-panel").dataset.error = String(failed);
  byId("report").setAttribute("aria-busy", String(running));
  byId("status-title").textContent = running ? "Running analysis" : failed ? "Analysis could not finish" : state.status === "complete" ? "Analysis complete" : result ? "Saved results" : "Ready to run";
  let message = state.message || "";
  if (running) {
    const elapsed = Math.floor(state.elapsed_seconds || 0);
    message = `Processing the listening data and evaluating four methods. ${elapsed}s elapsed.`;
    if (result) message += " Previous results remain below.";
  } else if (failed && result) {
    message += " The last successful results remain below.";
  } else if (result && state.updated_at) {
    const date = new Date(state.updated_at);
    if (!Number.isNaN(date.getTime())) message += ` Saved ${date.toLocaleString()}.`;
  }
  byId("status-message").textContent = message;
  byId("report").hidden = !result;
  byId("empty").hidden = Boolean(result) || running;
  if (result) {
    // Polling updates status without replacing table nodes or keyboard focus.
    const serialized = JSON.stringify(result);
    if (displayedResult !== serialized) {
      renderReport(result);
      displayedResult = serialized;
    }
    byId("verification").textContent = state.checked === true
      ? "Reference check passed. All numerical results and song labels match the recorded Hadoop baseline."
      : "These results have not been checked against the reference in this session.";
  }
  clearTimeout(pollTimer);
  if (running) pollTimer = setTimeout(refresh, 1000);
}

async function request(path, options = {}, { allowConflict = false } = {}) {
  const response = await fetch(path, { ...options, signal: AbortSignal.timeout(15000), cache: "no-store" });
  const data = await response.json();
  if (!response.ok && !(allowConflict && response.status === 409)) {
    const error = new Error(data.message || data.error || "The server could not complete the request.");
    error.status = response.status;
    error.requestRejected = true;
    throw error;
  }
  return data;
}

function showRequestError(error) {
  clearTimeout(pollTimer);
  if (error.status === 401) {
    showSignedOut(error.message, { focusUsername: true });
    return;
  }
  byId("status-panel").hidden = false;
  byId("status-panel").dataset.error = "true";
  byId("report").setAttribute("aria-busy", "false");
  byId("status-title").textContent = error.requestRejected ? "Request could not be completed" : "Connection interrupted";
  byId("status-message").textContent = error.requestRejected ? error.message : "Could not reach the local server. Keep it running, then retry the connection.";
  byId("retry").textContent = error.requestRejected ? "Refresh status" : "Retry connection";
  byId("retry").hidden = false;
  byId("run").disabled = true;
  byId("run").textContent = "Run analysis";
}

async function refresh() {
  const user = signedInUser;
  if (!user) return;
  try {
    const state = await request("/api/status");
    if (signedInUser !== user) return;
    render(state);
  } catch (error) {
    if (signedInUser !== user) return;
    showRequestError(error);
  }
}

async function loadCatalogAndProfile() {
  const user = signedInUser;
  if (!user) return;
  try {
    if (!catalogLoaded) {
      const catalog = await request("/api/catalog");
      if (signedInUser !== user) return;
      catalogSongs = catalog.songs || [];
      catalogLoaded = true;
      populateSongOptions(byId("song-filter").value);
      const samples = catalog.samples || [];
      byId("sample-select").replaceChildren(...samples.map((sample) => {
        const option = document.createElement("option");
        option.value = sample.listener_id;
        option.textContent = sample.label;
        return option;
      }));
      byId("sample-select").disabled = samples.length === 0;
      byId("load-sample").disabled = samples.length === 0;
    }
    const method = encodeURIComponent(byId("rec-method").value);
    const profile = await request(`/api/profile?method=${method}`);
    if (signedInUser !== user) return;
    renderProfile(profile);
  } catch (error) {
    if (signedInUser !== user) return;
    if (error.status === 401) {
      showRequestError(error);
    } else {
      setProfileError(error.message);
    }
  }
}

async function mutateProfile(path, payload) {
  if (profilePending || !signedInUser) return;
  const user = signedInUser;
  profilePending = true;
  byId("save-rating").disabled = true;
  byId("load-sample").disabled = true;
  setProfileError("");
  try {
    const profile = await request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, method: byId("rec-method").value }),
    });
    if (signedInUser !== user) return;
    renderProfile(profile);
  } catch (error) {
    if (signedInUser !== user) return;
    if (error.status === 401) {
      showRequestError(error);
    } else {
      setProfileError(error.message);
    }
  } finally {
    profilePending = false;
    byId("save-rating").disabled = byId("song-select").options.length === 0;
    byId("load-sample").disabled = byId("sample-select").options.length === 0;
  }
}

function saveRating(songId, rating) {
  return mutateProfile("/api/ratings", { song_id: songId, rating });
}

function removeRating(songId) {
  return mutateProfile("/api/ratings/delete", { song_id: songId });
}

async function initialize() {
  clearTimeout(pollTimer);
  byId("retry").hidden = true;
  byId("status-panel").hidden = false;
  byId("status-panel").dataset.error = "false";
  byId("status-title").textContent = "Checking your session…";
  byId("status-message").textContent = "Connecting to the local server.";
  try {
    const session = await request("/api/session");
    if (session.authenticated && session.username) {
      showSignedIn(session.username);
      await Promise.all([refresh(), loadCatalogAndProfile()]);
    } else {
      showSignedOut();
    }
  } catch (error) {
    byId("auth-panel").hidden = true;
    byId("account-controls").hidden = true;
    showRequestError(error);
  }
}

byId("auth-toggle").addEventListener("click", () => {
  if (authPending) return;
  setAuthMode(!registerMode);
  byId("username").focus();
});

byId("auth-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (authPending) return;
  setAuthError("");
  const username = byId("username").value.trim();
  const password = byId("password").value;
  if (registerMode) {
    if (password.length < 12 || password.length > 128) {
      setAuthError("Use a password with 12–128 characters.");
      byId("password").focus();
      return;
    }
    if (password !== byId("confirm-password").value) {
      setAuthError("Passwords do not match.");
      byId("confirm-password").focus();
      return;
    }
  }
  setAuthBusy(true);
  try {
    const endpoint = registerMode ? "/api/register" : "/api/login";
    const session = await request(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    setAuthBusy(false);
    showSignedIn(session.username);
    byId("status-panel").focus();
    await Promise.all([refresh(), loadCatalogAndProfile()]);
  } catch (error) {
    setAuthBusy(false);
    if (error.requestRejected) {
      setAuthError(error.message);
    } else {
      byId("auth-panel").hidden = true;
      showRequestError(error);
    }
  }
});

byId("song-filter").addEventListener("input", (event) => {
  populateSongOptions(event.target.value);
});

byId("rating-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const songId = byId("song-select").value;
  const rating = Number.parseInt(byId("rating-value").value, 10);
  if (!songId || Number.isNaN(rating)) return;
  saveRating(songId, rating);
});

byId("load-sample").addEventListener("click", () => {
  const listenerId = byId("sample-select").value;
  if (!listenerId) return;
  mutateProfile("/api/ratings/sample", { listener_id: listenerId });
});

byId("rec-method").addEventListener("change", () => {
  loadCatalogAndProfile();
});

byId("logout").addEventListener("click", async () => {
  if (requestPending || authPending) return;
  requestPending = true;
  clearTimeout(pollTimer);
  byId("logout").disabled = true;
  byId("run").disabled = true;
  try {
    await request("/api/logout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    showSignedOut("", { focusUsername: true });
  } catch (error) {
    requestPending = false;
    byId("logout").disabled = false;
    showRequestError(error);
  }
});

byId("run").addEventListener("click", async () => {
  if (requestPending || !signedInUser) return;
  requestPending = true;
  clearTimeout(pollTimer);
  byId("run").disabled = true;
  byId("run").textContent = "Starting analysis…";
  try {
    const state = await request("/api/run", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    }, { allowConflict: true });
    requestPending = false;
    render(state);
  } catch (error) {
    requestPending = false;
    showRequestError(error);
  }
});

byId("retry").addEventListener("click", () => {
  if (signedInUser) {
    refresh();
    loadCatalogAndProfile();
  } else {
    initialize();
  }
});

initialize();
