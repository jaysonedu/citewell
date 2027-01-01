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
const lookupHintEl = document.getElementById("lookup-hint");
const inspectorEl = document.getElementById("inspector");
const readerEl = document.getElementById("reader");
const historyEl = document.getElementById("history");
const historyEmptyEl = document.getElementById("history-empty");
const saveQueryEl = document.getElementById("save-query");
const savedQueriesEl = document.getElementById("saved-queries");
const savedEmptyEl = document.getElementById("saved-empty");
const exportActionsEl = document.getElementById("export-actions");
const exportMarkdownEl = document.getElementById("export-markdown");
const exportJsonEl = document.getElementById("export-json");
const exportSessionEl = document.getElementById("export-session");
const copyCitationsEl = document.getElementById("copy-citations");
let lastAnswer = null;
const uploadFormEl = document.getElementById("upload-form");
const replaceFormEl = document.getElementById("replace-form");
const replaceTextEl = document.getElementById("replace-text");
let openNote = null;
const uploadFilenameEl = document.getElementById("upload-filename");
const uploadTextEl = document.getElementById("upload-text");
const settingsFormEl = document.getElementById("settings-form");
const settingsModeEl = document.getElementById("settings-mode");
const settingsKEl = document.getElementById("settings-k");
const settingsMaxPerDocEl = document.getElementById("settings-max-per-doc");
const settingsRerankEl = document.getElementById("settings-rerank");
const askTagEl = document.getElementById("ask-tag");
const holdingsTagEl = document.getElementById("holdings-tag");
const askCollectionEl = document.getElementById("ask-collection");
const holdingsCollectionEl = document.getElementById("holdings-collection");
const exportCatalogEl = document.getElementById("export-catalog");
const sourceSearchFormEl = document.getElementById("source-search-form");
const sourceSearchEl = document.getElementById("source-search");
const sourceSearchResultsEl = document.getElementById("source-search-results");
const sourceSearchEmptyEl = document.getElementById("source-search-empty");
const bookmarkPassageEl = document.getElementById("bookmark-passage");
const bookmarksEl = document.getElementById("bookmarks");
const bookmarksEmptyEl = document.getElementById("bookmarks-empty");
const citationStyleEl = document.getElementById("citation-style");
const sourceNoteFormEl = document.getElementById("source-note-form");
const sourceNoteTextEl = document.getElementById("source-note-text");
const sourceNoteSavedEl = document.getElementById("source-note-saved");
const clearSourceNoteEl = document.getElementById("clear-source-note");
const relatedSourcesPanelEl = document.getElementById("related-sources-panel");
const relatedSourcesEl = document.getElementById("related-sources");
const relatedSourcesEmptyEl = document.getElementById("related-sources-empty");
const readingOutlinePanelEl = document.getElementById("reading-outline-panel");
const readingOutlineEl = document.getElementById("reading-outline");
const readingOutlineEmptyEl = document.getElementById("reading-outline-empty");
const bibliographyEl = document.getElementById("bibliography");
const bibliographyEmptyEl = document.getElementById("bibliography-empty");
const passageRerankEl = document.getElementById("passage-rerank");
const cutoffEl = document.getElementById("cutoff");
const cutoffSummaryEl = document.getElementById("cutoff-summary");
let citationStyle = "card";
let readingSettings = { k: 4, mode: "hybrid", max_per_doc: 2, rerank: false };
let catalogTags = [];
let catalogCollections = [];

const LOOKUP_HINT = "Enter looks up · Shift+Enter adds a line · BM25, dense, or hybrid";
let holdings = [];
let history = [];
const clearRecentEl = document.getElementById("clear-recent");
let runtimeAlignment = { encoder: "", index_encoder: "", aligned: true };

function canonicalEncoder(name) {
  const raw = String(name || "").trim();
  const key = raw.toLowerCase();
  if (!key) {
    return "";
  }
  if (key === "hash" || key === "hashing" || key === "hashing-v1") {
    return "hashing-v1";
  }
  if (
    key === "minilm" ||
    key === "dense" ||
    key === "all-minilm-l6-v2" ||
    key === "sentence-transformers/all-minilm-l6-v2"
  ) {
    return "sentence-transformers/all-MiniLM-L6-v2";
  }
  return raw;
}

function encodersAligned(live, persisted) {
  const left = canonicalEncoder(live);
  const right = canonicalEncoder(persisted);
  return Boolean(left && right && left === right);
}

function renderLookupHint(runtime) {
  if (!lookupHintEl) {
    return;
  }
  const live = runtime && (runtime.encoder || "");
  const persisted = runtime && (runtime.index_encoder || "");
  const namesMatch = encodersAligned(live, persisted);
  const showMismatch = Boolean(live && persisted) && !namesMatch;
  lookupHintEl.textContent = showMismatch ? `${LOOKUP_HINT} · encoder mismatch` : LOOKUP_HINT;
}

function rememberRuntime(runtime) {
  if (!runtime) {
    return;
  }
  runtimeAlignment = {
    encoder: runtime.encoder || runtimeAlignment.encoder,
    index_encoder: runtime.index_encoder || runtimeAlignment.index_encoder,
    aligned: runtime.aligned,
  };
  renderLookupHint(runtimeAlignment);
}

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
  lastAnswer = null;
  if (copyCitationsEl) {
    copyCitationsEl.hidden = true;
  }
  renderBibliography(null);
}

function renderBibliography(payload) {
  const bibliography = payload && payload.bibliography ? payload.bibliography : null;
  const entries = bibliography && bibliography.entries ? bibliography.entries : [];
  const abstained = Boolean(payload && payload.abstained);
  if (!bibliographyEl) {
    return;
  }
  if (!payload) {
    bibliographyEl.innerHTML = "";
    if (bibliographyEmptyEl) {
      bibliographyEmptyEl.hidden = false;
      bibliographyEmptyEl.textContent = "Sources cited in the current answer appear here.";
    }
    return;
  }
  if (abstained || !entries.length) {
    bibliographyEl.innerHTML = "";
    if (bibliographyEmptyEl) {
      bibliographyEmptyEl.hidden = false;
      bibliographyEmptyEl.textContent = abstained
        ? "The reading room abstained, so no sources are listed."
        : "No sources were cited in this answer.";
    }
    return;
  }
  if (bibliographyEmptyEl) {
    bibliographyEmptyEl.hidden = true;
  }
  bibliographyEl.innerHTML = entries
    .map(
      (entry) => `
        <li>
          <button type="button" class="text-link" data-doc-id="${escapeHtml(entry.doc_id)}">
            ${escapeHtml(entry.title || entry.doc_id)}
          </button>
          <span class="holding-tags">${escapeHtml(entry.doc_id)}${
            (entry.chunk_ids || []).length ? ` · ${escapeHtml((entry.chunk_ids || []).join(", "))}` : ""
          }</span>
        </li>
      `,
    )
    .join("");
}

function citationCopyText(citation, style = citationStyle) {
  const title = citation.title || citation.doc_id || "Untitled";
  const source = citation.chunk_id
    ? `${citation.doc_id} / ${citation.chunk_id}`
    : citation.doc_id || "";
  const snippet = String(citation.snippet || "").replace(/\s+/g, " ").trim();
  if (style === "apa") {
    return `${title} (${citation.doc_id || ""}). "${snippet}"`;
  }
  if (style === "mla") {
    return `"${snippet}." ${title}.`;
  }
  if (style === "chicago") {
    return `"${snippet}." ${title} (${source}).`;
  }
  return `${title} (${source})\n"${snippet}"`;
}

function citationsCopyText(payload) {
  const citations = (payload && payload.citations) || [];
  if (payload && payload.abstained) {
    return `${payload.question || ""}\n\nNo citations.`.trim();
  }
  if (!citations.length) {
    return "No citations.";
  }
  const body = citations.map((citation) => citationCopyText(citation)).join("\n\n");
  return payload && payload.question ? `${payload.question}\n\n${body}` : body;
}

async function copyText(content, successMessage) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(content);
    } else {
      const area = document.createElement("textarea");
      area.value = content;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    setStatus(successMessage);
  } catch (_error) {
    setStatus("Could not copy that citation.", true);
  }
}

function renderEmptyInspector() {
  cutoffSummaryEl.hidden = true;
  inspectorEl.classList.add("empty");
  inspectorEl.innerHTML = `<p class="empty-copy">Hits and scores appear here after a lookup.</p>`;
}

function renderEmptyReader() {
  readerEl.classList.add("empty");
  readerEl.innerHTML = `<p class="empty-copy">Choose a holding or a citation to open the source note.</p>`;
  openNote = null;
  if (replaceFormEl) {
    replaceFormEl.hidden = true;
  }
  if (bookmarkPassageEl) {
    bookmarkPassageEl.hidden = true;
  }
  clearSourceSearch();
  clearSourceNoteForm();
  clearRelatedSources();
  clearReadingOutline();
}

function clearReadingOutline() {
  if (readingOutlinePanelEl) {
    readingOutlinePanelEl.hidden = true;
  }
  if (readingOutlineEl) {
    readingOutlineEl.innerHTML = "";
  }
  if (readingOutlineEmptyEl) {
    readingOutlineEmptyEl.hidden = true;
  }
}

function renderReadingOutline(sections, docId) {
  const items = sections || [];
  if (readingOutlinePanelEl) {
    readingOutlinePanelEl.hidden = false;
  }
  if (readingOutlineEl) {
    readingOutlineEl.innerHTML = items
      .map(
        (section) => `
          <li>
            <button
              type="button"
              class="text-link"
              data-doc-id="${escapeHtml(docId)}"
              data-start="${escapeHtml(String(section.start ?? ""))}"
              data-end="${escapeHtml(String(section.end ?? ""))}"
              data-snippet=""
            >
              ${escapeHtml(section.title || `Section ${section.index}`)}
            </button>
          </li>
        `,
      )
      .join("");
  }
  if (readingOutlineEmptyEl) {
    readingOutlineEmptyEl.hidden = items.length > 0;
  }
}

async function loadReadingOutline(docId) {
  if (!docId) {
    clearReadingOutline();
    return;
  }
  try {
    const response = await fetch(`/documents/${encodeURIComponent(docId)}/outline`);
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Could not load the reading outline.");
    }
    renderReadingOutline(payload.sections || [], docId);
  } catch (error) {
    renderReadingOutline([], docId);
    if (readingOutlineEmptyEl) {
      readingOutlineEmptyEl.hidden = false;
      readingOutlineEmptyEl.textContent = error.message;
    }
  }
}

function clearRelatedSources() {
  if (relatedSourcesPanelEl) {
    relatedSourcesPanelEl.hidden = true;
  }
  if (relatedSourcesEl) {
    relatedSourcesEl.innerHTML = "";
  }
  if (relatedSourcesEmptyEl) {
    relatedSourcesEmptyEl.hidden = true;
  }
}

function renderRelatedSources(items) {
  const related = items || [];
  if (relatedSourcesPanelEl) {
    relatedSourcesPanelEl.hidden = false;
  }
  if (relatedSourcesEl) {
    relatedSourcesEl.innerHTML = related
      .map(
        (item) => `
          <li>
            <button type="button" class="text-link" data-doc-id="${escapeHtml(item.doc_id)}">
              ${escapeHtml(item.title || item.doc_id)}
            </button>
            <span class="related-excerpt">${escapeHtml(item.excerpt || "")}</span>
          </li>
        `,
      )
      .join("");
  }
  if (relatedSourcesEmptyEl) {
    relatedSourcesEmptyEl.hidden = related.length > 0;
  }
}

async function loadRelatedSources(docId) {
  if (!docId) {
    clearRelatedSources();
    return;
  }
  try {
    const response = await fetch(
      `/documents/${encodeURIComponent(docId)}/related?k=5`,
    );
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Could not load related sources.");
    }
    renderRelatedSources(payload.related || []);
  } catch (error) {
    renderRelatedSources([]);
    if (relatedSourcesEmptyEl) {
      relatedSourcesEmptyEl.hidden = false;
      relatedSourcesEmptyEl.textContent = error.message;
    }
  }
}

function clearSourceNoteForm() {
  if (sourceNoteFormEl) {
    sourceNoteFormEl.hidden = true;
  }
  if (sourceNoteTextEl) {
    sourceNoteTextEl.value = "";
  }
  if (sourceNoteSavedEl) {
    sourceNoteSavedEl.hidden = true;
    sourceNoteSavedEl.textContent = "";
  }
}

function showSourceNote(note) {
  if (sourceNoteFormEl) {
    sourceNoteFormEl.hidden = false;
  }
  const text = note && note.text ? String(note.text) : "";
  if (sourceNoteTextEl) {
    sourceNoteTextEl.value = text;
  }
  if (sourceNoteSavedEl) {
    sourceNoteSavedEl.hidden = !text;
    sourceNoteSavedEl.textContent = text ? "Saved personal note." : "";
  }
}

function clearSourceSearch() {
  if (sourceSearchFormEl) {
    sourceSearchFormEl.hidden = true;
  }
  if (sourceSearchEl) {
    sourceSearchEl.value = "";
  }
  if (sourceSearchResultsEl) {
    sourceSearchResultsEl.hidden = true;
    sourceSearchResultsEl.innerHTML = "";
  }
  if (sourceSearchEmptyEl) {
    sourceSearchEmptyEl.hidden = true;
  }
}

function showSourceSearch() {
  if (sourceSearchFormEl) {
    sourceSearchFormEl.hidden = false;
  }
}

function noteMarkdown(payload) {
  const tags = (payload.tags || []).join(", ");
  const collection = payload.collection ? `collection: ${payload.collection}\n` : "";
  return (
    `---\nid: ${payload.doc_id}\ntitle: ${payload.title}\n` +
    `tags: [${tags}]\n${collection}---\n\n${payload.text || ""}`
  );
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
    `dense #${formatRank(item.dense_rank)} (${formatScore(item.dense_score)})` +
    (String(item.source || "").endsWith("+passage") ? ` · rerank ${formatScore(item.score)}` : "") +
    (typeof item.relevance === "number" ? ` · relevance ${item.relevance.toFixed(2)}` : "")
  );
}

function uniqueCitations(citations) {
  const seen = new Set();
  const unique = [];
  for (const citation of citations) {
    const key = String(citation.snippet || "")
      .replace(/\s+/g, " ")
      .trim()
      .toLowerCase();
    if (!key || seen.has(key)) {
      continue;
    }
    seen.add(key);
    unique.push(citation);
  }
  return unique;
}

function renderRetrievalMeta(payload) {
  const retrieval = payload.retrieval || payload;
  const mode = retrieval.mode || "hybrid";
  const k = retrieval.k || kEl.value;
  const encoder = payload.encoder || retrieval.encoder || "";
  const cap = retrieval.max_per_doc ? ` · max ${retrieval.max_per_doc}/note` : "";
  retrievalMetaEl.hidden = false;
  const reranked = retrieval.passage_rerank ? " · passage rerank" : "";
  retrievalMetaEl.textContent = `Retrieval · mode ${mode} · k ${k} · encoder ${encoder}${cap}${reranked}`;
}

function renderPassages(citations) {
  return uniqueCitations(citations)
    .slice(0, 3)
    .map(
      (citation, index) => `
        <figure class="passage">
          <blockquote>
            <p>“${escapeHtml(citation.snippet)}”</p>
          </blockquote>
          <figcaption>
            Passage ${index + 1} ·
            <button type="button" class="text-link" data-doc-id="${escapeHtml(citation.doc_id)}" data-start="${escapeHtml(String(citation.start ?? ""))}" data-end="${escapeHtml(String(citation.end ?? ""))}" data-snippet="${escapeHtml(citation.snippet || "")}">
              ${escapeHtml(citation.title)}
            </button>
            <span>${escapeHtml(citation.doc_id)}</span>
          </figcaption>
        </figure>
      `
    )
    .join("");
}

function renderSources(sources) {
  if (!sources || !sources.length) {
    return "";
  }
  const items = sources
    .map(
      (source) => `
        <li>
          <button type="button" class="text-link" data-doc-id="${escapeHtml(source.doc_id)}">
            ${escapeHtml(source.title)}
          </button>
        </li>
      `
    )
    .join("");
  return `<ul class="source-list">${items}</ul>`;
}

function feedbackMark(payload) {
  const mark = payload && payload.feedback;
  if (!mark || typeof mark.helpful !== "boolean") {
    return "";
  }
  return mark.helpful ? "Marked helpful." : "Marked not helpful.";
}

function renderFeedbackControls(payload) {
  const mark = feedbackMark(payload);
  const helpful = payload && payload.feedback && payload.feedback.helpful === true;
  const unhelpful = payload && payload.feedback && payload.feedback.helpful === false;
  return `
    <div class="answer-feedback">
      <button type="button" class="text-link${helpful ? " is-marked" : ""}" data-feedback="helpful">Helpful</button>
      <button type="button" class="text-link${unhelpful ? " is-marked" : ""}" data-feedback="not-helpful">Not helpful</button>
      <p class="hint" id="feedback-mark">${escapeHtml(mark || "Mark this answer helpful or not.")}</p>
    </div>
  `;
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
      ${renderFeedbackControls(payload)}
    `;
    renderRetrievalMeta(payload);
    renderInspector(payload.hits || (payload.retrieval && payload.retrieval.hits) || []);
    renderEmptyReader();
    return;
  }
  const citations = payload.citations || [];
  const passages = citations.length
    ? `<div class="passages">${renderPassages(citations)}</div>`
    : `<p class="empty-copy">${escapeHtml(payload.answer || "No quoted passages were returned.")}</p>`;
  const grounded = payload.grounded === false ? " · quotes not grounded" : "";
  answerPanel.innerHTML = `
    <h2>Answer</h2>
    <p class="lede">${escapeHtml(payload.answer.split("\n")[0] || "Quoted passages:")}</p>
    ${renderSources(payload.sources || [])}
    ${passages}
    <p class="hint">${escapeHtml(encoder)}${escapeHtml(grounded)}</p>
    ${renderFeedbackControls(payload)}
  `;
  renderRetrievalMeta(payload);
  renderInspector(payload.hits || (payload.retrieval && payload.retrieval.hits) || []);
}

function renderCitations(citations, abstained = false) {
  if (copyCitationsEl) {
    copyCitationsEl.hidden = false;
  }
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
          <h3>
            <button type="button" class="text-link" data-doc-id="${escapeHtml(citation.doc_id)}" data-start="${escapeHtml(String(citation.start ?? ""))}" data-end="${escapeHtml(String(citation.end ?? ""))}" data-snippet="${escapeHtml(citation.snippet || "")}">
              ${escapeHtml(citation.title)}
            </button>
          </h3>
          <blockquote>“${escapeHtml(citation.snippet)}”</blockquote>
          <p class="styled-citation">${escapeHtml(citationCopyText(citation))}</p>
          <p class="card-scores">${escapeHtml(scoreLine(citation))}</p>
          <p class="card-actions">
            <button type="button" class="text-link" data-copy-citation="${index}">Copy citation</button>
            <button type="button" class="text-link" data-bookmark-citation="${index}">Bookmark passage</button>
          </p>
        </article>
      `
    )
    .join("");
}

function renderInspector(hits) {
  if (!hits.length) {
    renderEmptyInspector();
    return;
  }
  inspectorEl.classList.remove("empty");
  const rows = hits
    .map(
      (hit) => `
        <tr>
          <td>${escapeHtml(String(hit.rank || ""))}</td>
          <td>
            <button type="button" class="text-link" data-doc-id="${escapeHtml(hit.doc_id)}" data-start="${escapeHtml(String(hit.start ?? ""))}" data-end="${escapeHtml(String(hit.end ?? ""))}" data-snippet="${escapeHtml(hit.text || "")}">
              ${escapeHtml(hit.title || hit.doc_id)}
            </button>
          </td>
          <td>${escapeHtml(hit.chunk_id || "")}</td>
          <td>${escapeHtml(hit.source || "")}</td>
          <td>${escapeHtml(scoreLine(hit))}</td>
        </tr>
      `
    )
    .join("");
  inspectorEl.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Note</th>
          <th>Chunk</th>
          <th>Source</th>
          <th>Scores</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderCutoffSummary(payload) {
  const retrieval = payload.retrieval || {};
  cutoffSummaryEl.hidden = !retrieval.cutoff || Boolean(payload.abstained);
  if (cutoffSummaryEl.hidden) {
    return;
  }
  const dropped = retrieval.dropped || [];
  const kept = (payload.hits || []).length;
  const items = dropped
    .map(
      (hit) =>
        `<li>${escapeHtml(hit.title || hit.doc_id)} (${escapeHtml(hit.chunk_id)}) · relevance ${hit.relevance.toFixed(2)}</li>`,
    )
    .join("");
  cutoffSummaryEl.innerHTML = `
    <p>Cutoff ${retrieval.cutoff.toFixed(2)} kept ${kept} and dropped ${dropped.length} ${dropped.length === 1 ? "passage" : "passages"}.</p>
    ${items ? `<ul>${items}</ul>` : ""}
  `;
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
    max_per_doc: Number(readingSettings.max_per_doc || 2),
    cutoff: Number(cutoffEl.value),
    passage_rerank: passageRerankEl.checked,
    tag: askTagEl && askTagEl.value ? askTagEl.value : null,
    collection: askCollectionEl && askCollectionEl.value ? askCollectionEl.value : null,
  };
}

function fillNamedSelect(selectEl, emptyLabel, values) {
  if (!selectEl) {
    return;
  }
  const current = selectEl.value;
  selectEl.innerHTML = `<option value="">${escapeHtml(emptyLabel)}</option>`
    + values
      .map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`)
      .join("");
  if (values.includes(current)) {
    selectEl.value = current;
  }
}

function renderHoldings() {
  const needle = holdingsFilterEl.value.trim().toLowerCase();
  const tag = holdingsTagEl ? holdingsTagEl.value : "";
  const collection = holdingsCollectionEl ? holdingsCollectionEl.value : "";
  const visible = holdings.filter((doc) => {
    const tags = (doc.tags || []).join(" ");
    const haystack = `${doc.title} ${doc.doc_id} ${tags} ${doc.collection || ""}`.toLowerCase();
    const matchesText = !needle || haystack.includes(needle);
    const matchesTag = !tag || (doc.tags || []).includes(tag);
    const matchesCollection = !collection || doc.collection === collection;
    return matchesText && matchesTag && matchesCollection;
  });
  holdingsEl.innerHTML = visible
    .map(
      (doc) => `
        <li>
          <button type="button" class="text-link" data-doc-id="${escapeHtml(doc.doc_id)}">
            ${escapeHtml(doc.title)}
          </button>
          <span class="holding-tags">${escapeHtml((doc.tags || []).join(" · ") || "untagged")}${
            doc.collection ? ` · ${escapeHtml(doc.collection)}` : ""
          }</span>
        </li>
      `
    )
    .join("");
  holdingsEmptyEl.hidden = visible.length > 0;
}

function renderHistory() {
  historyEmptyEl.hidden = history.length > 0;
  if (clearRecentEl) {
    clearRecentEl.hidden = history.length === 0;
  }
  historyEl.innerHTML = history
    .map(
      (item, index) => {
        const mark =
          item.feedback && typeof item.feedback.helpful === "boolean"
            ? item.feedback.helpful
              ? " · helpful"
              : " · not helpful"
            : "";
        return `
        <li>
          <button type="button" class="text-link history-item" data-history-index="${index}">
            ${escapeHtml(item.question)}${escapeHtml(mark)}
          </button>
        </li>
      `;
      },
    )
    .join("");
}

async function loadRecentQuestions() {
  try {
    const response = await fetch("/recent-questions");
    if (!response.ok) {
      throw new Error("Could not load recent questions.");
    }
    const payload = await response.json();
    history = payload.questions || [];
    renderHistory();
  } catch (error) {
    historyEmptyEl.hidden = false;
    historyEmptyEl.textContent = error.message;
  }
}

function renderReaderText(text, highlight) {
  const start = highlight && typeof highlight.start === "number" ? highlight.start : null;
  const end = highlight && typeof highlight.end === "number" ? highlight.end : null;
  if (start === null || end === null || start < 0 || end <= start || end > text.length) {
    return `<p class="reader-text">${escapeHtml(text)}</p>`;
  }
  return (
    `<p class="reader-text">${escapeHtml(text.slice(0, start))}` +
    `<mark id="supporting-passage">${escapeHtml(text.slice(start, end))}</mark>` +
    `${escapeHtml(text.slice(end))}</p>`
  );
}

async function openDocument(docId, passage = null) {
  if (!docId) {
    return;
  }
  readerEl.classList.remove("empty");
  readerEl.innerHTML = `<p class="empty-copy">Opening ${escapeHtml(docId)}…</p>`;
  try {
    const params = new URLSearchParams();
    if (passage && passage.snippet) {
      params.set("snippet", passage.snippet);
    }
    if (passage && passage.start !== "" && passage.start != null) {
      params.set("start", String(passage.start));
    }
    if (passage && passage.end !== "" && passage.end != null) {
      params.set("end", String(passage.end));
    }
    const query = params.toString();
    const response = await fetch(
      `/documents/${encodeURIComponent(docId)}${query ? `?${query}` : ""}`,
    );
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "Could not open that note.");
    }
    readerEl.innerHTML = `
      <p class="card-meta">${escapeHtml(payload.doc_id)} · ${escapeHtml(String(payload.words))} words${
        payload.collection ? ` · ${escapeHtml(payload.collection)}` : ""
      }</p>
      <h3>${escapeHtml(payload.title)}</h3>
      ${renderReaderText(payload.text || "", payload.highlight)}
    `;
    const previousId = openNote && openNote.doc_id;
    openNote = payload;
    if (replaceFormEl && replaceTextEl) {
      replaceFormEl.hidden = false;
      replaceTextEl.value = noteMarkdown(payload);
    }
    if (previousId && previousId !== payload.doc_id) {
      if (sourceSearchResultsEl) {
        sourceSearchResultsEl.hidden = true;
        sourceSearchResultsEl.innerHTML = "";
      }
      if (sourceSearchEmptyEl) {
        sourceSearchEmptyEl.hidden = true;
      }
      if (sourceSearchEl) {
        sourceSearchEl.value = "";
      }
    }
    showSourceSearch();
    showSourceNote(payload.source_note);
    await loadReadingOutline(payload.doc_id);
    await loadRelatedSources(payload.doc_id);
    if (bookmarkPassageEl) {
      bookmarkPassageEl.hidden = !(payload.highlight && payload.highlight.start != null);
    }
    const mark = document.getElementById("supporting-passage");
    if (mark) {
      mark.scrollIntoView({ block: "center" });
    }
  } catch (error) {
    readerEl.innerHTML = `<p class="empty-copy">${escapeHtml(error.message)}</p>`;
    openNote = null;
    if (replaceFormEl) {
      replaceFormEl.hidden = true;
    }
    if (bookmarkPassageEl) {
      bookmarkPassageEl.hidden = true;
    }
    clearSourceSearch();
    clearSourceNoteForm();
    clearRelatedSources();
    clearReadingOutline();
  }
}

function renderBookmarks(bookmarks) {
  const items = bookmarks || [];
  if (bookmarksEmptyEl) {
    bookmarksEmptyEl.hidden = items.length > 0;
  }
  if (!bookmarksEl) {
    return;
  }
  bookmarksEl.innerHTML = items
    .map(
      (item) => `
        <li>
          <button
            type="button"
            class="text-link"
            data-bookmark-id="${escapeHtml(item.id)}"
            data-doc-id="${escapeHtml(item.doc_id)}"
            data-start="${escapeHtml(String(item.start ?? ""))}"
            data-end="${escapeHtml(String(item.end ?? ""))}"
            data-snippet="${escapeHtml(item.snippet || "")}"
          >
            ${escapeHtml(item.title || item.doc_id)}
          </button>
          <button type="button" class="text-link" data-delete-bookmark="${escapeHtml(item.id)}">
            Remove
          </button>
        </li>
      `,
    )
    .join("");
}

async function loadBookmarks() {
  try {
    const response = await fetch("/bookmarks");
    if (!response.ok) {
      throw new Error("Could not load passage bookmarks.");
    }
    const payload = await response.json();
    renderBookmarks(payload.bookmarks || []);
  } catch (error) {
    if (bookmarksEmptyEl) {
      bookmarksEmptyEl.hidden = false;
      bookmarksEmptyEl.textContent = error.message;
    }
  }
}

async function savePassageBookmark(passage) {
  if (!passage || !passage.doc_id) {
    setStatus("Open a cited passage before bookmarking it.", true);
    return;
  }
  const response = await fetch("/bookmarks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      doc_id: passage.doc_id,
      title: passage.title || "",
      snippet: passage.snippet || "",
      start: passage.start === "" || passage.start == null ? null : Number(passage.start),
      end: passage.end === "" || passage.end == null ? null : Number(passage.end),
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not bookmark that passage.";
    setStatus(typeof detail === "string" ? detail : "Could not bookmark that passage.", true);
    return;
  }
  setStatus("Passage bookmarked.");
  await loadBookmarks();
}

async function searchOpenNote(query) {
  if (!openNote || !openNote.doc_id) {
    setStatus("Open a note before searching it.", true);
    return;
  }
  const cleaned = String(query || "").trim();
  if (!cleaned) {
    setStatus("Write a search before looking inside this note.", true);
    return;
  }
  const response = await fetch(
    `/documents/${encodeURIComponent(openNote.doc_id)}/search?q=${encodeURIComponent(cleaned)}`,
  );
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not search that note.";
    setStatus(typeof detail === "string" ? detail : "Could not search that note.", true);
    return;
  }
  const matches = payload.matches || [];
  if (sourceSearchResultsEl) {
    sourceSearchResultsEl.hidden = matches.length === 0;
    sourceSearchResultsEl.innerHTML = matches
      .map(
        (match) => `
          <li>
            <button
              type="button"
              class="text-link"
              data-doc-id="${escapeHtml(openNote.doc_id)}"
              data-start="${escapeHtml(String(match.start ?? ""))}"
              data-end="${escapeHtml(String(match.end ?? ""))}"
              data-snippet="${escapeHtml(match.text || "")}"
            >
              ${escapeHtml(match.snippet || match.text || "")}
            </button>
          </li>
        `,
      )
      .join("");
  }
  if (sourceSearchEmptyEl) {
    sourceSearchEmptyEl.hidden = matches.length > 0;
  }
  setStatus(
    matches.length
      ? `${matches.length} matching passage${matches.length === 1 ? "" : "s"} in this note.`
      : "No passages in this note match that search.",
  );
}

function passageFromCitation(citation) {
  if (!citation) {
    return null;
  }
  return {
    snippet: citation.snippet || citation.text || "",
    start: citation.start,
    end: citation.end,
  };
}

async function loadHoldings() {
  try {
    const response = await fetch("/catalog");
    if (!response.ok) {
      throw new Error("Could not load the handbook catalog.");
    }
    const payload = await response.json();
    holdings = payload.documents || [];
    catalogTags = payload.tags || [];
    catalogCollections = payload.collections || [];
    fillNamedSelect(askTagEl, "All notes", catalogTags);
    fillNamedSelect(holdingsTagEl, "All tags", catalogTags);
    fillNamedSelect(askCollectionEl, "All collections", catalogCollections);
    fillNamedSelect(holdingsCollectionEl, "All collections", catalogCollections);
    renderHoldings();
  } catch (error) {
    holdingsEl.innerHTML = `<li>${escapeHtml(error.message)}</li>`;
  }
}

async function loadHealth() {
  try {
    const ready = await fetch("/ready");
    const payload = await ready.json();
    if (payload.rerank_available) {
      rerankControl.hidden = false;
    }
    const health = await fetch("/health");
    const healthPayload = health.ok ? await health.json() : {};
    if (healthPayload.rerank_available) {
      rerankControl.hidden = false;
    }
    rememberRuntime({
      encoder: payload.encoder || healthPayload.encoder,
      index_encoder: payload.index_encoder || healthPayload.index_encoder,
      aligned: payload.aligned,
    });
    if (ready.ok && payload.status === "ready") {
      runtimeMetaEl.textContent =
        `${payload.chunks} chunks · encoder ${payload.encoder} · ready`;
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
    renderEmptyInspector();
    renderEmptyReader();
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
    rememberRuntime({
      encoder: payload.encoder,
      index_encoder: payload.index_encoder || runtimeAlignment.index_encoder,
      aligned: payload.aligned,
    });
    lastAnswer = payload;
    if (payload.citation_style) {
      citationStyle = payload.citation_style;
      if (citationStyleEl) {
        citationStyleEl.value = citationStyle;
      }
    }
    renderAnswer(payload);
    renderCutoffSummary(payload);
    renderCitations(payload.citations || [], Boolean(payload.abstained));
    renderBibliography(payload);
    if (exportActionsEl) {
      exportActionsEl.hidden = false;
    }
    await loadRecentQuestions();
    await loadUnanswered();
    loadHealth();
    if (!payload.abstained && payload.citations && payload.citations[0]) {
      openDocument(payload.citations[0].doc_id, passageFromCitation(payload.citations[0]));
    }
  } catch (error) {
    setStatus(error.message, true);
    answerPanel.classList.add("empty");
    answerPanel.classList.remove("abstain");
    answerPanel.innerHTML = `
      <h2>Answer</h2>
      <p class="empty-copy">The lookup did not complete. Check that the index is loaded, then try again.</p>
    `;
    renderEmptyCitations();
    renderBibliography(null);
    renderEmptyInspector();
    renderEmptyReader();
    retrievalMetaEl.hidden = true;
    if (exportActionsEl) {
      exportActionsEl.hidden = true;
    }
  } finally {
    button.disabled = false;
  }
}

function renderSavedQueries(queries) {
  const items = queries || [];
  savedEmptyEl.hidden = items.length > 0;
  savedQueriesEl.innerHTML = items
    .map(
      (item) => `
        <li>
          <button type="button" class="text-link" data-saved-id="${escapeHtml(item.id)}">
            ${escapeHtml(item.question)}
          </button>
          <button type="button" class="text-link" data-delete-saved="${escapeHtml(item.id)}">
            Remove
          </button>
        </li>
      `,
    )
    .join("");
  savedQueriesEl._queries = items;
}

async function loadSavedQueries() {
  try {
    const response = await fetch("/saved-queries");
    if (!response.ok) {
      throw new Error("Could not load saved queries.");
    }
    const payload = await response.json();
    renderSavedQueries(payload.queries || []);
  } catch (error) {
    savedEmptyEl.hidden = false;
    savedEmptyEl.textContent = error.message;
  }
}

async function saveCurrentQuery() {
  const query = currentQuery();
  if (!query.question) {
    setStatus("Write a question before saving it.", true);
    return;
  }
  const response = await fetch("/saved-queries", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: query.question,
      mode: query.mode,
      k: query.k,
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not save that query.";
    setStatus(typeof detail === "string" ? detail : "Could not save that query.", true);
    return;
  }
  setStatus("Query saved.");
  await loadSavedQueries();
}

kEl.addEventListener("input", () => {
  kValueEl.textContent = kEl.value;
});

saveQueryEl.addEventListener("click", () => {
  saveCurrentQuery();
});

async function downloadExport(format) {
  const query = currentQuery();
  if (!query.question) {
    setStatus("Look up a question before exporting citations.", true);
    return;
  }
  const response = await fetch("/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...query, format }),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not export citations.";
    setStatus(typeof detail === "string" ? detail : "Could not export citations.", true);
    return;
  }
  const blob = new Blob([payload.content], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = payload.filename || "citewell-citations.txt";
  link.click();
  URL.revokeObjectURL(url);
}

exportMarkdownEl.addEventListener("click", () => {
  downloadExport("markdown");
});

exportJsonEl.addEventListener("click", () => {
  downloadExport("json");
});

async function downloadSessionExport(format) {
  const response = await fetch("/session-export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format }),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not export the reading session.";
    setStatus(typeof detail === "string" ? detail : "Could not export the reading session.", true);
    return;
  }
  const blob = new Blob([payload.content], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = payload.filename || "citewell-session.md";
  link.click();
  URL.revokeObjectURL(url);
}

if (exportSessionEl) {
  exportSessionEl.addEventListener("click", () => {
    downloadSessionExport("markdown");
  });
}

async function downloadCatalogExport(format) {
  const params = new URLSearchParams({ format });
  if (holdingsTagEl && holdingsTagEl.value) {
    params.set("tag", holdingsTagEl.value);
  }
  if (holdingsCollectionEl && holdingsCollectionEl.value) {
    params.set("collection", holdingsCollectionEl.value);
  }
  const response = await fetch(`/catalog-export?${params.toString()}`);
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not export the catalog.";
    setStatus(typeof detail === "string" ? detail : "Could not export the catalog.", true);
    return;
  }
  const blob = new Blob([payload.content], { type: "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = payload.filename || "citewell-catalog.md";
  link.click();
  URL.revokeObjectURL(url);
}

if (exportCatalogEl) {
  exportCatalogEl.addEventListener("click", () => {
    downloadCatalogExport("markdown");
  });
}

function applySettings(settings) {
  readingSettings = {
    k: Number(settings.k || 4),
    mode: settings.mode || "hybrid",
    max_per_doc: Number(settings.max_per_doc || 2),
    rerank: Boolean(settings.rerank),
  };
  modeEl.value = readingSettings.mode;
  kEl.value = String(readingSettings.k);
  kValueEl.textContent = String(readingSettings.k);
  if (rerankEl) {
    rerankEl.checked = readingSettings.rerank;
  }
  settingsModeEl.value = readingSettings.mode;
  settingsKEl.value = String(readingSettings.k);
  settingsMaxPerDocEl.value = String(readingSettings.max_per_doc);
  settingsRerankEl.checked = readingSettings.rerank;
}

function applyCitationStyle(style) {
  citationStyle = style || "card";
  if (citationStyleEl) {
    citationStyleEl.value = citationStyle;
  }
  if (lastAnswer) {
    renderAnswer(lastAnswer);
    renderCitations(lastAnswer.citations || [], Boolean(lastAnswer.abstained));
    renderBibliography(lastAnswer);
  }
}

async function loadCitationStyle() {
  try {
    const response = await fetch("/citation-style");
    if (!response.ok) {
      throw new Error("Could not load the citation style.");
    }
    const payload = await response.json();
    applyCitationStyle(payload.style || "card");
  } catch (error) {
    setStatus(error.message, true);
  }
}

if (citationStyleEl) {
  citationStyleEl.addEventListener("change", async () => {
    const response = await fetch("/citation-style", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ style: citationStyleEl.value }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail || "Could not save the citation style.";
      setStatus(typeof detail === "string" ? detail : "Could not save the citation style.", true);
      return;
    }
    applyCitationStyle(payload.style || citationStyleEl.value);
    setStatus(`Citation style set to ${citationStyle}.`);
  });
}

async function loadSettings() {
  try {
    const response = await fetch("/settings");
    if (!response.ok) {
      throw new Error("Could not load settings.");
    }
    applySettings(await response.json());
  } catch (error) {
    setStatus(error.message, true);
  }
}

settingsFormEl.addEventListener("submit", async (event) => {
  event.preventDefault();
  const response = await fetch("/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      mode: settingsModeEl.value,
      k: Number(settingsKEl.value),
      max_per_doc: Number(settingsMaxPerDocEl.value),
      rerank: Boolean(settingsRerankEl.checked),
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not save settings.";
    setStatus(typeof detail === "string" ? detail : "Could not save settings.", true);
    return;
  }
  applySettings(payload);
  setStatus("Settings saved.");
});

if (sourceSearchFormEl) {
  sourceSearchFormEl.addEventListener("submit", async (event) => {
    event.preventDefault();
    await searchOpenNote(sourceSearchEl ? sourceSearchEl.value : "");
  });
}

if (sourceNoteFormEl) {
  sourceNoteFormEl.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!openNote || !openNote.doc_id) {
      setStatus("Open a source before saving a personal note.", true);
      return;
    }
    const text = sourceNoteTextEl ? sourceNoteTextEl.value : "";
    const response = await fetch("/source-notes", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: openNote.doc_id, text }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail || "Could not save that personal note.";
      setStatus(typeof detail === "string" ? detail : "Could not save that personal note.", true);
      return;
    }
    openNote.source_note = payload;
    showSourceNote(payload);
    setStatus("Personal note saved.");
  });
}

if (clearSourceNoteEl) {
  clearSourceNoteEl.addEventListener("click", async () => {
    if (!openNote || !openNote.doc_id) {
      setStatus("Open a source before clearing a personal note.", true);
      return;
    }
    const response = await fetch(`/source-notes/${encodeURIComponent(openNote.doc_id)}`, {
      method: "DELETE",
    });
    if (!response.ok && response.status !== 404) {
      setStatus("Could not clear that personal note.", true);
      return;
    }
    openNote.source_note = null;
    showSourceNote(null);
    setStatus("Personal note cleared.");
  });
}

if (bookmarkPassageEl) {
  bookmarkPassageEl.addEventListener("click", () => {
    if (!openNote || !openNote.doc_id) {
      setStatus("Open a cited passage before bookmarking it.", true);
      return;
    }
    const highlight = openNote.highlight || {};
    savePassageBookmark({
      doc_id: openNote.doc_id,
      title: openNote.title,
      snippet: highlight.text || "",
      start: highlight.start,
      end: highlight.end,
    });
  });
}

if (replaceFormEl) {
  replaceFormEl.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!openNote || !openNote.doc_id) {
      setStatus("Open a note before replacing it.", true);
      return;
    }
    const response = await fetch(`/documents/${encodeURIComponent(openNote.doc_id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: replaceTextEl.value }),
    });
    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail || "Could not replace that note.";
      setStatus(typeof detail === "string" ? detail : "Could not replace that note.", true);
      return;
    }
    setStatus(`Replaced ${payload.title} and rebuilt the index.`);
    await loadHoldings();
    loadHealth();
    openDocument(payload.doc_id);
  });
}

uploadFormEl.addEventListener("submit", async (event) => {
  event.preventDefault();
  const response = await fetch("/documents", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: uploadFilenameEl.value.trim(),
      text: uploadTextEl.value,
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    const detail = payload.detail || "Could not upload that note.";
    setStatus(typeof detail === "string" ? detail : "Could not upload that note.", true);
    return;
  }
  setStatus(`Uploaded ${payload.title} and rebuilt the index.`);
  uploadFormEl.reset();
  await loadHoldings();
  loadHealth();
});

holdingsFilterEl.addEventListener("input", renderHoldings);
if (holdingsTagEl) {
  holdingsTagEl.addEventListener("change", renderHoldings);
}
if (holdingsCollectionEl) {
  holdingsCollectionEl.addEventListener("change", renderHoldings);
}

chipsEl.addEventListener("click", (event) => {
  const chip = event.target.closest(".chip");
  if (!chip) {
    return;
  }
  questionEl.value = chip.dataset.question || "";
  questionEl.focus();
  form.requestSubmit();
});

if (copyCitationsEl) {
  copyCitationsEl.addEventListener("click", () => {
    if (!lastAnswer) {
      setStatus("Look up a question before copying citations.", true);
      return;
    }
    copyText(citationsCopyText(lastAnswer), "Copied the current answer's citations.");
  });
}

document.body.addEventListener("click", (event) => {
  const feedbackButton = event.target.closest("[data-feedback]");
  if (feedbackButton) {
    if (!lastAnswer || !lastAnswer.question) {
      setStatus("Look up a question before marking the answer.", true);
      return;
    }
    fetch("/answer-feedback", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: lastAnswer.question,
        helpful: feedbackButton.dataset.feedback === "helpful",
      }),
    })
      .then(async (response) => {
        const payload = await response.json();
        if (!response.ok) {
          const detail = payload.detail || "Could not save that mark.";
          throw new Error(typeof detail === "string" ? detail : "Could not save that mark.");
        }
        lastAnswer.feedback = payload;
        renderAnswer(lastAnswer);
        await loadRecentQuestions();
        setStatus(payload.helpful ? "Marked this answer helpful." : "Marked this answer not helpful.");
      })
      .catch((error) => setStatus(error.message, true));
    return;
  }
  const copyOne = event.target.closest("[data-copy-citation]");
  if (copyOne) {
    const citation = ((lastAnswer && lastAnswer.citations) || [])[Number(copyOne.dataset.copyCitation)];
    if (!citation) {
      setStatus("That citation is no longer on the page.", true);
      return;
    }
    copyText(citationCopyText(citation), "Copied one citation.");
    return;
  }
  const bookmarkOne = event.target.closest("[data-bookmark-citation]");
  if (bookmarkOne) {
    const citation = ((lastAnswer && lastAnswer.citations) || [])[Number(bookmarkOne.dataset.bookmarkCitation)];
    if (!citation) {
      setStatus("That citation is no longer on the page.", true);
      return;
    }
    savePassageBookmark(citation);
    return;
  }
  const deleteBookmark = event.target.closest("[data-delete-bookmark]");
  if (deleteBookmark) {
    fetch(`/bookmarks/${deleteBookmark.dataset.deleteBookmark}`, { method: "DELETE" })
      .then((response) => {
        if (!response.ok) {
          throw new Error("Could not remove that bookmark.");
        }
        return loadBookmarks();
      })
      .catch((error) => setStatus(error.message, true));
    return;
  }
  const link = event.target.closest("[data-doc-id]");
  if (link) {
    openDocument(link.dataset.docId, {
      snippet: link.dataset.snippet || "",
      start: link.dataset.start,
      end: link.dataset.end,
    });
    return;
  }
  const deleteSaved = event.target.closest("[data-delete-saved]");
  if (deleteSaved) {
    fetch(`/saved-queries/${deleteSaved.dataset.deleteSaved}`, { method: "DELETE" })
      .then((response) => {
        if (!response.ok) {
          throw new Error("Could not remove that saved query.");
        }
        return loadSavedQueries();
      })
      .catch((error) => setStatus(error.message, true));
    return;
  }
  const savedItem = event.target.closest("[data-saved-id]");
  if (savedItem) {
    const item = (savedQueriesEl._queries || []).find(
      (query) => query.id === savedItem.dataset.savedId,
    );
    if (!item) {
      return;
    }
    questionEl.value = item.question || "";
    if (item.mode) {
      modeEl.value = item.mode;
    }
    if (item.k) {
      kEl.value = String(item.k);
      kValueEl.textContent = String(item.k);
    }
    form.requestSubmit();
    return;
  }
  const historyItem = event.target.closest("[data-history-index]");
  if (!historyItem) {
    return;
  }
  const item = history[Number(historyItem.dataset.historyIndex)];
  if (!item) {
    return;
  }
  questionEl.value = item.question || "";
  if (item.mode) {
    modeEl.value = item.mode;
  }
  if (item.k) {
    kEl.value = String(item.k);
    kValueEl.textContent = String(item.k);
  }
  if (askTagEl) {
    askTagEl.value = item.tag || "";
  }
  if (askCollectionEl) {
    askCollectionEl.value = item.collection || "";
  }
  form.requestSubmit();
});

if (clearRecentEl) {
  clearRecentEl.addEventListener("click", async () => {
    const response = await fetch("/recent-questions", { method: "DELETE" });
    if (!response.ok) {
      setStatus("Could not clear recent questions.", true);
      return;
    }
    history = [];
    renderHistory();
  });
}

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

const ablationEl = document.getElementById("ablation");
const runAblationEl = document.getElementById("run-ablation");

function ablationCell(row, key, baseline) {
  const value = row[key].toFixed(3);
  const delta = row.delta[key];
  if (row.name === baseline || Math.abs(delta) < 0.0005) {
    return `<td>${value}</td>`;
  }
  const tone = delta > 0 ? "gain" : "loss";
  return `<td>${value} <span class="delta ${tone}">${delta > 0 ? "+" : ""}${delta.toFixed(3)}</span></td>`;
}

function renderAblation(report) {
  const rows = report.rows
    .map(
      (row) => `
        <tr${row.name === report.best ? ' class="best"' : ""}>
          <td>${escapeHtml(row.description)}${row.name === report.best ? " (best)" : ""}</td>
          ${["recall_at_k", "mrr", "citation_precision"].map((key) => ablationCell(row, key, report.baseline)).join("")}
          <td>${row.mean_citations.toFixed(2)}</td>
          <td>${row.abstain_accuracy.toFixed(3)}</td>
        </tr>`,
    )
    .join("");
  ablationEl.innerHTML = `
    <p class="ablation-meta">${report.n_answerable} answerable and ${report.n_unanswerable} unanswerable questions · k ${report.k} · ${escapeHtml(report.encoder)}</p>
    <table>
      <thead>
        <tr><th>Setup</th><th>Recall</th><th>MRR</th><th>Precision</th><th>Cited</th><th>Abstain</th></tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

runAblationEl.addEventListener("click", async () => {
  runAblationEl.disabled = true;
  ablationEl.innerHTML = '<p class="empty-copy">Running the comparison…</p>';
  try {
    const response = await fetch(`/ablation?k=${encodeURIComponent(kEl.value)}`);
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(typeof payload.detail === "string" ? payload.detail : "The ablation failed.");
    }
    renderAblation(payload);
  } catch (error) {
    ablationEl.innerHTML = `<p class="empty-copy">${escapeHtml(error.message)}</p>`;
  } finally {
    runAblationEl.disabled = false;
  }
});

const unansweredEl = document.getElementById("unanswered");
const unansweredSummaryEl = document.getElementById("unanswered-summary");
const unansweredGapsEl = document.getElementById("unanswered-gaps");
const clearUnansweredEl = document.getElementById("clear-unanswered");
let unanswered = [];

function renderUnanswered(summary) {
  unanswered = summary.questions || [];
  const empty = unanswered.length === 0;
  clearUnansweredEl.hidden = empty;
  const gaps = summary.gap_terms || [];
  unansweredGapsEl.hidden = gaps.length === 0;
  unansweredGapsEl.textContent = `Missing terms: ${gaps.map((gap) => `${gap.term} (${gap.questions})`).join(", ")}`;
  unansweredSummaryEl.textContent = empty
    ? "No unanswered questions. Questions the handbook cannot answer are collected here."
    : `${summary.count} ${summary.count === 1 ? "question" : "questions"} across ${summary.total_asks} ${summary.total_asks === 1 ? "ask" : "asks"}`;
  unansweredEl.innerHTML = unanswered
    .map((item, index) => {
      const reason = item.reason === "no_hits" ? "no matching passages" : `coverage ${Math.round(item.coverage * 100)}%`;
      const scope = [item.tag && `tag ${item.tag}`, item.collection && `collection ${item.collection}`].filter(Boolean);
      const meta = [`asked ${item.count}×`, reason, ...scope].join(" · ");
      const missing = (item.missing_terms || []).join(", ");
      const closest = item.closest
        ? `<button type="button" class="text-link" data-closest="${escapeHtml(item.closest.doc_id)}">Closest: ${escapeHtml(item.closest.title)}</button>`
        : "";
      return `
        <li>
          <strong>${escapeHtml(item.question)}</strong>
          <span class="unanswered-meta">${escapeHtml(meta)}${missing ? ` · missing ${escapeHtml(missing)}` : ""}</span>
          <span class="unanswered-actions">
            <button type="button" class="text-link" data-retry="${index}">Ask again</button>
            ${closest}
            <button type="button" class="text-link" data-dismiss="${escapeHtml(item.id)}">Dismiss</button>
          </span>
        </li>`;
    })
    .join("");
}

async function loadUnanswered(path = "/unanswered", method = "GET") {
  try {
    const response = await fetch(path, { method });
    if (!response.ok) {
      throw new Error("Could not load unanswered questions.");
    }
    renderUnanswered(await response.json());
  } catch (error) {
    unansweredSummaryEl.textContent = error.message;
  }
}

unansweredEl.addEventListener("click", (event) => {
  const target = event.target.closest("button");
  if (!target) {
    return;
  }
  if (target.dataset.dismiss) {
    loadUnanswered(`/unanswered/${encodeURIComponent(target.dataset.dismiss)}`, "DELETE");
  } else if (target.dataset.closest) {
    openDocument(target.dataset.closest);
    readerEl.scrollIntoView({ block: "center" });
  } else if (target.dataset.retry !== undefined) {
    const item = unanswered[Number(target.dataset.retry)];
    questionEl.value = item.question;
    modeEl.value = item.mode || "hybrid";
    kEl.value = item.k || 4;
    kValueEl.textContent = kEl.value;
    askTagEl.value = item.tag || "";
    askCollectionEl.value = item.collection || "";
    form.scrollIntoView({ block: "start" });
    submitQuestion();
  }
});

clearUnansweredEl.addEventListener("click", () => loadUnanswered("/unanswered", "DELETE"));

renderEmptyAnswer();
renderEmptyCitations();
renderEmptyInspector();
renderHistory();
loadHoldings();
loadHealth();
loadSavedQueries();
loadRecentQuestions();
loadBookmarks();
loadCitationStyle();
loadSettings();

loadUnanswered();
