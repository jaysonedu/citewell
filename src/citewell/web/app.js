const form = document.getElementById("ask-form");
const questionEl = document.getElementById("question");
const button = document.getElementById("ask-button");
const statusEl = document.getElementById("status");
const answerPanel = document.getElementById("answer-panel");
const citationsEl = document.getElementById("citations");
const holdingsEl = document.getElementById("holdings");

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
  answerPanel.innerHTML = `
    <h2>Answer</h2>
    <p class="empty-copy">The reading room is quiet. Enter a question and the cited passages will appear here.</p>
  `;
}

function renderEmptyCitations() {
  citationsEl.classList.add("empty");
  citationsEl.innerHTML = `<p class="empty-copy">No cards yet. Sources are listed only after a lookup.</p>`;
}

function renderAnswer(payload) {
  answerPanel.classList.remove("empty");
  const encoder = payload.encoder ? `Encoder: ${payload.encoder}` : "";
  answerPanel.innerHTML = `
    <h2>Answer</h2>
    <p>${escapeHtml(payload.answer)}</p>
    <p class="hint">${escapeHtml(encoder)}</p>
  `;
}

function renderCitations(citations) {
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

async function loadHoldings() {
  try {
    const response = await fetch("/docs-index");
    if (!response.ok) {
      throw new Error("Could not load the handbook index.");
    }
    const payload = await response.json();
    holdingsEl.innerHTML = payload.documents
      .map((doc) => `<li>${escapeHtml(doc.title)}</li>`)
      .join("");
  } catch (error) {
    holdingsEl.innerHTML = `<li>${escapeHtml(error.message)}</li>`;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question) {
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
      body: JSON.stringify({ question, k: 4 }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail || "The lookup failed.";
      throw new Error(typeof detail === "string" ? detail : "The lookup failed.");
    }
    setStatus("");
    renderAnswer(payload);
    renderCitations(payload.citations || []);
  } catch (error) {
    setStatus(error.message, true);
    answerPanel.classList.add("empty");
    answerPanel.innerHTML = `
      <h2>Answer</h2>
      <p class="empty-copy">The lookup did not complete. Check that the index is loaded, then try again.</p>
    `;
    renderEmptyCitations();
  } finally {
    button.disabled = false;
  }
});

renderEmptyAnswer();
renderEmptyCitations();
loadHoldings();
