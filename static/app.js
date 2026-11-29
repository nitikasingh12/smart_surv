const $ = (s) => document.querySelector(s);
let file = null, jobId = null, timer = null, busy = false;

const drop = $("#drop"), input = $("#file"), runBtn = $("#run");

function setFile(f) {
  if (!f) return;
  file = f;
  drop.classList.add("has");
  $("#drop-text").innerHTML = "";
  const n = document.createElement("div");
  n.textContent = f.name;
  const s = document.createElement("small");
  s.textContent = (f.size / 1048576).toFixed(1) + " MB";
  $("#drop-text").append(n, s);
  runBtn.disabled = false;
}
input.addEventListener("change", () => setFile(input.files[0]));
["dragenter", "dragover"].forEach((e) =>
  drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) =>
  drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => setFile(ev.dataTransfer.files[0]));

$("#max_frames").addEventListener("input", (e) => ($("#mf-val").textContent = e.target.value));
$("#ocr_every").addEventListener("input", (e) => ($("#oc-val").textContent = e.target.value));

function setStatus(msg, cls = "") {
  const el = $("#status");
  el.textContent = msg;
  el.className = "status " + cls;
}

runBtn.addEventListener("click", async () => {
  if (!file) return;
  runBtn.disabled = true;
  $("#results").hidden = true;
  $("#live-img").hidden = true;
  $("#placeholder").hidden = false;
  $("#progress").hidden = false;
  $("#bar").style.width = "0%";
  setStatus("Uploading…");

  const fd = new FormData();
  fd.append("file", file);
  fd.append("max_frames", $("#max_frames").value);
  fd.append("ocr_every", $("#ocr_every").value);
  fd.append("kmeans", $("#kmeans").checked ? "true" : "false");

  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Upload failed");
    jobId = j.job_id;
    setStatus("Queued…");
    clearInterval(timer);
    timer = setInterval(poll, 800);
  } catch (e) {
    setStatus(e.message, "err");
    runBtn.disabled = false;
  }
});

async function poll() {
  if (busy || !jobId) return;
  busy = true;
  try {
    const r = await fetch("/api/status/" + jobId);
    const s = await r.json();
    if (!r.ok) throw new Error(s.error || "Lost the job");

    if (s.has_live) {
      const img = $("#live-img");
      img.src = "/api/live/" + jobId + "?t=" + Date.now();
      img.hidden = false;
      $("#placeholder").hidden = true;
    }
    if (s.status === "running") {
      const pct = s.kind === "video" ? Math.round((s.done_frames / s.total) * 100) : 50;
      $("#bar").style.width = pct + "%";
      setStatus(s.kind === "video"
        ? `Processing frame ${s.done_frames} / ${s.total}`
        : "Analysing image…");
    } else if (s.status === "saving") {
      $("#bar").style.width = "100%";
      setStatus("Saving results to Supabase…");
    } else if (s.status === "done") {
      clearInterval(timer);
      $("#bar").style.width = "100%";
      if (s.db_error) setStatus("Done, but saving to Supabase failed: " + s.db_error, "warn");
      else setStatus(s.saved ? "Done ✔ saved to Supabase" : "Done ✔", "ok");
      runBtn.disabled = false;
      showResults(s);
      if (s.saved) loadHistory();
    } else if (s.status === "error") {
      clearInterval(timer);
      setStatus("Error: " + s.error, "err");
      runBtn.disabled = false;
    }
  } catch (e) {
    clearInterval(timer);
    setStatus(e.message, "err");
    runBtn.disabled = false;
  } finally {
    busy = false;
  }
}

function showResults(s) {
  const base = "/files/" + jobId + "/";
  const sm = s.summary || {};
  const stats = $("#stats");
  stats.innerHTML = "";
  const add = (val, label) => {
    const d = document.createElement("div");
    d.className = "stat";
    const b = document.createElement("b"); b.textContent = val;
    const sp = document.createElement("span"); sp.textContent = label;
    d.append(b, sp);
    stats.append(d);
    return d;
  };
  add(sm.frames, "Frames processed");
  add(sm.max_objects, "Max objects in a frame");
  add(sm.max_faces, "Max faces in a frame");
  add(sm.avg_motion_pct + "%", "Avg. motion area");
  const cls = add(Object.keys(sm.classes || {}).length, "Object classes");
  const tags = document.createElement("div");
  tags.className = "tags";
  Object.entries(sm.classes || {}).forEach(([k, v]) => {
    const t = document.createElement("i"); t.textContent = `${k} ×${v}`; tags.append(t);
  });
  cls.append(tags);

  const f = s.files || {};
  $("#video-card").hidden = !f.video;
  $("#report-card").hidden = !f.report;
  $("#image-card").hidden = !f.dashboard;
  $("#snap-card").hidden = !(f.snaps && f.snaps.length);

  if (f.video) {
    $("#video").src = base + f.video;
    $("#video-dl").href = base + f.video + "?download=1";
  }
  if (f.report) {
    $("#report-img").src = base + f.report;
    $("#report-dl").href = base + f.report + "?download=1";
  }
  if (f.dashboard) {
    $("#dash-img").src = base + f.dashboard;
    $("#dash-dl").href = base + f.dashboard + "?download=1";
  }
  const sn = $("#snaps");
  sn.innerHTML = "";
  (f.snaps || []).forEach((n) => {
    const im = document.createElement("img");
    im.src = base + n; im.alt = "Sample frame"; sn.append(im);
  });
  $("#ocr").textContent = s.text || "(no text found)";
  $("#results").hidden = false;
  $("#results").scrollIntoView({ behavior: "smooth" });
}

// ------------------------------------------------------------ history (Supabase)
async function loadHistory() {
  const body = $("#history tbody");
  try {
    const r = await fetch("/api/history");
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Could not load history");
    body.innerHTML = "";
    $("#history-empty").hidden = j.items.length > 0;
    j.items.forEach((it) => {
      const tr = document.createElement("tr");
      const cell = (txt) => { const td = document.createElement("td"); td.textContent = txt; tr.append(td); return td; };
      cell(new Date(it.created_at).toLocaleString());
      cell(it.filename || "-");
      cell(it.kind);
      cell(it.frames ?? "-");
      cell(it.max_objects ?? "-");
      cell(it.max_faces ?? "-");
      const links = document.createElement("td");
      [["Video", it.video_url], ["Image", it.dashboard_url], ["Report", it.report_url]].forEach(([t, u]) => {
        if (!u) return;
        const a = document.createElement("a");
        a.href = u; a.target = "_blank"; a.rel = "noopener"; a.textContent = t;
        links.append(a);
      });
      tr.append(links);
      const del = document.createElement("td");
      const b = document.createElement("button");
      b.className = "mini danger"; b.textContent = "Delete";
      b.onclick = async () => {
        if (!confirm("Delete this analysis and its files?")) return;
        b.disabled = true;
        await fetch("/api/history/" + it.id, { method: "DELETE" });
        loadHistory();
      };
      del.append(b); tr.append(del);
      body.append(tr);
    });
  } catch (e) {
    body.innerHTML = "";
    $("#history-empty").hidden = false;
    $("#history-empty").textContent = e.message;
  }
}
$("#refresh").addEventListener("click", loadHistory);

(async () => {
  try {
    const c = await (await fetch("/api/config")).json();
    if (c.database) { $("#history-card").hidden = false; loadHistory(); }
  } catch (e) { /* database optional */ }
})();
