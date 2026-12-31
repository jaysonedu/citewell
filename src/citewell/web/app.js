const form = document.getElementById("ask-form");
const questionEl = document.getElementById("question");
const button = document.getElementById("ask-button");
const statusEl = document.getElementById("status");
const answerPanel = document.getElementById("answer-panel");
const citationsEl = document.getElementById("citations");
const holdingsEl = document.getElementById("holdings");
const holdingsFilterEl = document.getElementById("holdings-filter");
const holdingsEmptyEl = document.getElementById("holdings-empty");
const chipsEl = document.getElementById("example-chips");
const modeEl = document.getElementById("mode");
const kEl = document.getElementById("k");
const kValueEl = document.getElementById("k-value");
const rerankEl = document.getElementById("rerank");
const rerankControl = document.getElementById("rerank-control");
const retrievalMetaEl = document.getElementById("retrieval-meta");
const runtimeMetaEl = document.getElementById("runtime-meta");

let holdings = [];

function setStatus(message, isError = false) {
  if (!message) {
    statusEl.hidden = true;
    statusEl.textContent = "";
    statusEl.classList.remove("error");
    return;
  }
  statusEl.hidden = false;
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
}

function renderEmptyAnswer() {
  answerPanel.classList.add("empty");
  answerPanel.classList.remove("abstain");
  answerPanel.innerHTML = `
    <h2>Answer</h2>
    <p class="empty-copy">The reading room is quiet. Enter a question and the cited passages will appear here.</p>
  `;
  retrievalMetaEl.hidden = true;
  retrievalMetaEl.textContent = "";
}

function renderEmptyCitations() {
  citationsEl.classList.add("empty");
  citationsEl.innerHTML = `<p class="empty-copy">No cards yet. Sources are listed only after a lookup.</p>`;
}

function formatScore(value) {
  return typeof value === "number" ? value.toFixed(4) : "n/a";
}

function formatRank(value) {
  return typeof value === "number" ? String(value) : "n/a";
}

function scoreLine(item) {
  return (
    `fused ${formatScore(item.rrf_score)} · ` +
    `BM25 #${formatRank(item.bm25_rank)} (${formatScore(item.bm25_score)}) · ` +
    `dense #${formatRank(item.dense_rank)} (${formatScore(item.dense_score)})`
  );
}

function renderRetrievalMeta(payload) {
  const retrieval = payload.retrieval || payload;
  const mode = retrieval.mode || "hybrid";
  const k = retrieval.k || kEl.value;
  const encoder = payload.encoder || retrieval.encoder || "";
  retrievalMetaEl.hidden = false;
  retrievalMetaEl.textContent = `Retrieval · mode ${mode} · k ${k} · encoder ${encoder}`;
}

function renderPassages(citations) {
  return citations
    .slice(0, 3)
    .map(
      (citation, index) => `
        <figure class="passage">
          <blockquote>
            <p>“${escapeHtml(citation.snippet)}”</p>
          </blockquote>
          <figcaption>
            Passage ${index + 1} · ${escapeHtml(citation.title)}
            <span>${escapeHtml(citation.doc_id)}</span>
          </figcaption>
        </figure>
      `
    )
    .join("");
}

function renderAnswer(payload) {
  answerPanel.classList.remove("empty");
  answerPanel.classList.toggle("abstain", Boolean(payload.abstained));
  const encoder = payload.encoder ? `Encoder: ${payload.encoder}` : "";
  if (payload.abstained) {
    const coverage =
      typeof payload.coverage === "number" ? ` Coverage ${payload.coverage.toFixed(2)}.` : "";
    answerPanel.innerHTML = `
      <h2>Abstain</h2>
      <p class="abstain-copy">${escapeHtml(payload.answer)}</p>
      <p class="hint">${escapeHtml(encoder)}${escapeHtml(coverage)}</p>
    `;
    renderRetrievalMeta(payload);
    return;
  }
  const citations = payload.citations || [];
  const passages = citations.length
    ? `<div class="passages">${renderPassages(citations)}</div>`
    : `<p class="empty-copy">${escapeHtml(payload.answer || "No quoted passages were returned.")}</p>`;
  answerPanel.innerHTML = `
    <h2>Answer</h2>
    <p class="lede">The handbook notes support this answer. Quoted passages:</p>
    ${passages}
    <p class="hint">${escapeHtml(encoder)}</p>
  `;
  renderRetrievalMeta(payload);
}

function renderCitations(citations, abstained = false) {
  if (abstained) {
    citationsEl.classList.remove("empty");
    citationsEl.innerHTML = `<p class="empty-copy">The reading room abstained, so no citation cards are offered as support.</p>`;
    return;
  }
  if (!citations.length) {
    citationsEl.classList.remove("empty");
    citationsEl.innerHTML = `<p class="empty-copy">Nothing was retrieved, so there are no citation cards.</p>`;
    return;
  }
  citationsEl.classList.remove("empty");
  citationsEl.innerHTML = citations
    .map(
      (citation, index) => `
        <article class="card">
          <p class="card-meta">Card ${index + 1} · ${escapeHtml(citation.doc_id)}</p>
          <h3>${escapeHtml(citation.title)}</h3>
          <blockquote>“${escapeHtml(citation.snippet)}”</blockquote>
          <p class="card-scores">${escapeHtml(scoreLine(citation))}</p>
        </article>
      `
    )
    .join("");
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function currentQuery() {
  return {
    question: questionEl.value.trim(),
    k: Number(kEl.value),
    mode: modeEl.value,
    rerank: Boolean(rerankEl && rerankEl.checked),
  };
}

function renderHoldings() {
  const needle = holdingsFilterEl.value.trim().toLowerCase();
  const visible = holdings.filter((doc) => {
    const haystack = `${doc.title} ${doc.doc_id}`.toLowerCase();
    return !needle || haystack.includes(needle);
  });
  holdingsEl.innerHTML = visible
    .map((doc) => `<li>${escapeHtml(doc.title)}</li>`)
    .join("");
  holdingsEmptyEl.hidden = visible.length > 0;
}

async function loadHoldings() {
  try {
    const response = await fetch("/docs-index");
    if (!response.ok) {
      throw new Error("Could not load the handbook index.");
    }
    const payload = await response.json();
    holdings = payload.documents || [];
    renderHoldings();
  } catch (error) {
    holdingsEl.innerHTML = `<li>${escapeHtml(error.message)}</li>`;
  }
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) {
      return;
    }
    const payload = await response.json();
    if (payload.rerank_available) {
      rerankControl.hidden = false;
    }
    if (payload.status === "ok") {
      runtimeMetaEl.textContent =
        `${payload.chunks} chunks · encoder ${payload.encoder}`;
    } else {
      runtimeMetaEl.textContent = payload.detail || "Index is not ready.";
    }
  } catch (_error) {
    rerankControl.hidden = true;
    runtimeMetaEl.textContent = "Could not reach the reading-room API.";
  }
}

async function submitQuestion() {
  const query = currentQuery();
  if (!query.question) {
    setStatus("Write a question before looking it up.", true);
    renderEmptyAnswer();
    renderEmptyCitations();
    return;
  }

  button.disabled = true;
  setStatus("Searching the handbook…");
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(query),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail || "The lookup failed.";
      throw new Error(typeof detail === "string" ? detail : "The lookup failed.");
    }
    setStatus("");
    renderAnswer(payload);
    renderCitations(payload.citations || [], Boolean(payload.abstained));
  } catch (error) {
    setStatus(error.message, true);
    answerPanel.classList.add("empty");
    answerPanel.classList.remove("abstain");
    answerPanel.innerHTML = `
      <h2>Answer</h2>
      <p class="empty-copy">The lookup did not complete. Check that the index is loaded, then try again.</p>
    `;
    renderEmptyCitations();
    retrievalMetaEl.hidden = true;
  } finally {
    button.disabled = false;
  }
}

kEl.addEventListener("input", () => {
  kValueEl.textContent = kEl.value;
});

holdingsFilterEl.addEventListener("input", renderHoldings);

chipsEl.addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) {
    return;
  }
  questionEl.value = chip.dataset.question || "";
  questionEl.focus();
  form.requestSubmit();
});

questionEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  await submitQuestion();
});

renderEmptyAnswer();
renderEmptyCitations();
loadHoldings();
loadHealth();
