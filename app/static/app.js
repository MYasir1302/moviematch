// MovieMatch page behaviour: star ratings and live training status.
(function () {
  const token = document.querySelector('meta[name="csrf-token"]')?.content || "";

  function paint(group, stars) {
    group.querySelectorAll(".star").forEach((b) => {
      const v = Number(b.dataset.value);
      b.classList.toggle("on", stars >= v);
      b.classList.toggle("half", stars === v - 0.5);
      b.setAttribute("aria-pressed", stars >= v ? "true" : "false");
    });
    group.dataset.stars = String(stars);
    const label = group.parentElement.querySelector("[data-stars-label]");
    if (label) label.textContent = stars ? stars.toFixed(1) : "Not rated";
  }

  async function rate(movieId, stars) {
    const r = await fetch("/api/rate", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRF-Token": token },
      body: JSON.stringify({ movie_id: movieId, stars: stars }),
    });
    const data = await r.json().catch(() => ({ ok: false, error: "unexpected server reply" }));
    if (!r.ok || !data.ok) throw new Error(data.error || "could not save the rating");
    return data;
  }

  function updateCount(data) {
    document.querySelectorAll("[data-count]").forEach((el) => (el.textContent = Math.min(data.count, data.need)));
    const bar = document.querySelector("[data-count-bar]");
    if (bar) bar.style.width = Math.min(100, (100 * data.count) / data.need) + "%";
    const go = document.querySelector("[data-unlock]");
    if (go) {
      const open = data.count >= data.need;
      go.classList.toggle("off", !open);
      go.setAttribute("aria-disabled", open ? "false" : "true");
    }
  }

  document.addEventListener("click", async (e) => {
    const star = e.target.closest(".star");
    if (star) {
      const group = star.closest(".stars");
      const movie = Number(group.dataset.movie);
      const current = Number(group.dataset.stars || 0);
      let value = Number(star.dataset.value);
      if (value === current) value = 0; // clicking your own rating again removes it
      group.classList.add("busy");
      try {
        const data = await rate(movie, value);
        paint(group, data.stars);
        updateCount(data);
      } catch (err) {
        alert(err.message);
      } finally {
        group.classList.remove("busy");
      }
      return;
    }
    const remove = e.target.closest("[data-remove]");
    if (remove) {
      const row = remove.closest("tr");
      try {
        await rate(Number(remove.dataset.remove), 0);
        row.remove();
        const n = document.querySelectorAll("tbody tr").length;
        const c = document.querySelector("[data-total]");
        if (c) c.textContent = n;
      } catch (err) {
        alert(err.message);
      }
    }
  });

  // Admin page: poll the training status while a run is active.
  const live = document.querySelector("[data-live]");
  if (live) {
    const iters = Number(live.dataset.iters || 10);
    async function poll() {
      try {
        const s = await (await fetch("/admin/status")).json();
        const done = (s.iterations || []).length;
        live.querySelector("[data-progress]").style.width = (100 * done) / iters + "%";
        live.querySelector("[data-phase]").textContent =
          s.state === "exporting" ? "Exporting ratings…" : `Iteration ${done} of ${iters} · ${s.elapsed_s ?? 0}s`;
        (s.iterations || []).forEach((it) => {
          const tile = live.querySelector(`[data-iter="${it.iter}"]`);
          if (tile) tile.textContent = it.test_rmse.toFixed(4);
        });
        if (s.state === "done" || s.state === "failed") {
          window.location.reload();
          return;
        }
      } catch (err) {
        /* keep polling: the server may be busy */
      }
      setTimeout(poll, 2000);
    }
    poll();
  }
})();
