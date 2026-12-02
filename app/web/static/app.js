const state = {
  selectedDocId: null,
  selectedDocName: null,
};

const pdfInput = document.getElementById("pdfInput");
const fileNameLabel = document.getElementById("fileNameLabel");
const uploadForm = document.getElementById("uploadForm");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const uploadProgressWrap = document.getElementById("uploadProgressWrap");
const uploadProgressFill = document.getElementById("uploadProgressFill");
const uploadProgressText = document.getElementById("uploadProgressText");
const docList = document.getElementById("docList");
const refreshDocsBtn = document.getElementById("refreshDocsBtn");
const inspectTablesBtn = document.getElementById("inspectTablesBtn");
const tablePreviewList = document.getElementById("tablePreviewList");
const queryForm = document.getElementById("queryForm");
const questionInput = document.getElementById("questionInput");
const providerSelect = document.getElementById("providerSelect");
const askBtn = document.getElementById("askBtn");
const activeDocLabel = document.getElementById("activeDocLabel");
const queryError = document.getElementById("queryError");
const resultSection = document.getElementById("resultSection");
const responseMeta = document.getElementById("responseMeta");
const answerBody = document.getElementById("answerBody");
const citationsList = document.getElementById("citationsList");
const retrievedChunksList = document.getElementById("retrievedChunksList");

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderExcerptHtml(rawText) {
  const lines = String(rawText ?? "").split(/\r?\n/);
  const htmlParts = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trim();
    if (
      line.startsWith("|") &&
      i + 1 < lines.length &&
      /^\|\s*[-:|\s]+\|$/.test(lines[i + 1].trim())
    ) {
      const tableLines = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tableLines.push(lines[i].trim());
        i += 1;
      }
      htmlParts.push(markdownTableToHtml(tableLines));
    } else {
      if (line.length > 0) {
        htmlParts.push(`<p>${escapeHtml(line)}</p>`);
      }
      i += 1;
    }
  }
  return htmlParts.join("") || `<p>${escapeHtml(rawText)}</p>`;
}

function markdownTableToHtml(tableLines) {
  if (tableLines.length < 2) {
    return `<pre>${escapeHtml(tableLines.join("\n"))}</pre>`;
  }
  const parseRow = (ln) =>
    ln
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => escapeHtml(cell.trim()));

  const headers = parseRow(tableLines[0]);
  const bodyRows = tableLines.slice(2).map(parseRow);

  const ths = headers.map((h) => `<th>${h}</th>`).join("");
  const trs = bodyRows
    .map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join("")}</tr>`)
    .join("");

  return `<table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
}

function showUploadStatus(message, type = "info") {
  uploadStatus.textContent = message;
  uploadStatus.className = `status-msg ${type}`;
  uploadStatus.classList.remove("hidden");
}

function selectDocument(doc) {
  state.selectedDocId = doc.doc_id;
  state.selectedDocName = doc.filename;
  activeDocLabel.textContent = `Selected report: ${doc.filename} (${doc.total_pages} pages, ${doc.total_tables} tables)`;
  askBtn.disabled = false;
  inspectTablesBtn.disabled = false;
  tablePreviewList.innerHTML = `<p class="empty-state">Click Preview to inspect extracted tables.</p>`;
  renderDocListSelection();
}

function renderDocListSelection() {
  document.querySelectorAll(".doc-item").forEach((el) => {
    el.classList.toggle("active", el.dataset.docId === state.selectedDocId);
  });
}

async function loadDocuments() {
  try {
    const res = await fetch("/api/documents");
    const data = await res.json();
    const docs = data.documents || [];
    if (docs.length === 0) {
      docList.innerHTML = `<p class="empty-state">No reports indexed yet.</p>`;
      return;
    }

    docList.innerHTML = "";
    docs.forEach((doc) => {
      const item = document.createElement("div");
      item.className = "doc-item";
      item.dataset.docId = doc.doc_id;
      item.innerHTML = `
        <div class="doc-title">${escapeHtml(doc.filename)}</div>
        <div class="doc-meta">${doc.total_pages} pages &middot; ${doc.total_tables} tables &middot; ${doc.total_chunks} chunks</div>
      `;
      item.addEventListener("click", () => selectDocument(doc));
      docList.appendChild(item);
    });

    if (!state.selectedDocId && docs.length > 0) {
      selectDocument(docs[0]);
    } else {
      renderDocListSelection();
    }
  } catch (err) {
    docList.innerHTML = `<p class="empty-state">Error loading documents.</p>`;
  }
}

pdfInput.addEventListener("change", () => {
  const file = pdfInput.files[0];
  fileNameLabel.textContent = file ? file.name : "Choose corporate Annual Report (.pdf)";
});

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = pdfInput.files[0];
  if (!file) return;

  uploadBtn.disabled = true;
  uploadStatus.classList.add("hidden");
  uploadProgressWrap.classList.remove("hidden");
  uploadProgressFill.style.width = "2%";
  uploadProgressText.textContent = "Uploading PDF and starting PyMuPDF extraction...";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const startRes = await fetch("/api/documents/upload-async", {
      method: "POST",
      body: formData,
    });
    const startData = await startRes.json();
    if (!startRes.ok) {
      throw new Error(startData.detail || "Upload failed");
    }

    const jobId = startData.job_id;
    let doc = null;
    while (true) {
      await new Promise((r) => setTimeout(r, 400));
      const jobRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      const job = await jobRes.json();
      if (!jobRes.ok) {
        throw new Error(job.detail || "Progress check failed");
      }

      if (job.total_pages > 0) {
        uploadProgressFill.style.width = `${job.percent}%`;
        uploadProgressText.textContent = `Extracting page ${job.current_page} of ${job.total_pages} (${job.percent}%) · ${job.section || ""}`;
      }

      if (job.status === "done") {
        doc = job.document;
        break;
      }
      if (job.status === "error") {
        throw new Error(job.error || "Extraction failed");
      }
    }

    uploadProgressFill.style.width = "100%";
    uploadProgressText.textContent = "Extraction & indexing complete!";
    showUploadStatus(
      `Indexed "${doc.filename}": ${doc.total_pages} pages, ${doc.total_tables} tables, ${doc.total_chunks} chunks.`,
      "success"
    );
    await loadDocuments();
    selectDocument(doc);
  } catch (err) {
    uploadProgressWrap.classList.add("hidden");
    showUploadStatus(err.message, "error");
  } finally {
    uploadBtn.disabled = false;
  }
});

inspectTablesBtn.addEventListener("click", async () => {
  if (!state.selectedDocId) return;
  inspectTablesBtn.disabled = true;
  tablePreviewList.innerHTML = `<p class="empty-state">Loading extracted tables...</p>`;

  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/chunks?tables_only=true&limit=15`);
    const data = await res.json();
    const chunks = data.chunks || [];
    if (chunks.length === 0) {
      tablePreviewList.innerHTML = `<p class="empty-state">No tables detected in this PDF.</p>`;
      return;
    }

    tablePreviewList.innerHTML = "";
    chunks.forEach((chunk) => {
      const card = document.createElement("div");
      card.className = "chunk-card";
      card.innerHTML = `
        <div class="citation-header">
          <span class="pill pill-light">Page ${chunk.primary_page}</span>
          <span class="hint">${escapeHtml(chunk.section_header)}</span>
        </div>
        <div class="excerpt-box">${renderExcerptHtml(chunk.content)}</div>
      `;
      tablePreviewList.appendChild(card);
    });
  } catch (err) {
    tablePreviewList.innerHTML = `<p class="empty-state">Failed to load tables.</p>`;
  } finally {
    inspectTablesBtn.disabled = false;
  }
});

queryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.selectedDocId) return;

  const question = questionInput.value.trim();
  if (!question) return;

  queryError.classList.add("hidden");
  askBtn.disabled = true;
  askBtn.textContent = "Querying...";

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_id: state.selectedDocId,
        question,
        provider: providerSelect.value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Query failed");
    }
    renderQueryResult(data);
  } catch (err) {
    queryError.textContent = err.message;
    queryError.classList.remove("hidden");
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = "Run Audit Query";
  }
});

function renderQueryResult(data) {
  resultSection.classList.remove("hidden");
  responseMeta.innerHTML = `
    <span class="pill pill-light">${escapeHtml(data.provider.toUpperCase())} &middot; ${escapeHtml(data.model)}</span>
    <span class="pill ${data.found ? "pill-success" : "pill-warn"}">
      ${data.found ? "Grounded Answer" : "Not Found in Document"}
    </span>
  `;

  if (!data.found) {
    answerBody.innerHTML = `<div class="answer-not-found">${escapeHtml(data.answer)}</div>`;
  } else {
    answerBody.textContent = data.answer;
  }

  citationsList.innerHTML = "";
  const citations = data.citations || [];
  if (citations.length === 0) {
    citationsList.innerHTML = `<p class="empty-state">No source citations returned.</p>`;
  } else {
    citations.forEach((cit) => {
      const card = document.createElement("div");
      card.className = "citation-card";
      const badgeClass = cit.verified_in_source ? "pill-success" : "pill-warn";
      const badgeText = cit.verified_in_source ? "Verified in Extracted Source" : "Check Excerpt";
      card.innerHTML = `
        <div class="citation-header">
          <div>
            <span class="pill pill-light">Page ${cit.page_number}</span>
            <span class="pill pill-light">${escapeHtml(cit.section)}</span>
          </div>
          <span class="pill ${badgeClass}">${badgeText}</span>
        </div>
        <div class="excerpt-box">${renderExcerptHtml(cit.excerpt)}</div>
      `;
      citationsList.appendChild(card);
    });
  }

  retrievedChunksList.innerHTML = "";
  const retrieved = data.retrieved_chunks || [];
  if (retrieved.length === 0) {
    retrievedChunksList.innerHTML = `<p class="empty-state">No chunks retrieved.</p>`;
  } else {
    retrieved.forEach((item) => {
      const c = item.chunk;
      const card = document.createElement("div");
      card.className = "chunk-card";
      card.innerHTML = `
        <div class="citation-header">
          <div>
            <span class="pill pill-light">${escapeHtml(c.chunk_id)}</span>
            <span class="pill pill-light">Page(s): ${c.page_numbers.join(", ")}</span>
            <span class="pill pill-light">${escapeHtml(c.section_header)}</span>
            ${c.contains_table ? `<span class="pill pill-success">Table Intact</span>` : ""}
          </div>
          <span class="hint">Score: ${item.score}</span>
        </div>
        <div class="excerpt-box">${renderExcerptHtml(c.content)}</div>
      `;
      retrievedChunksList.appendChild(card);
    });
  }
}

refreshDocsBtn.addEventListener("click", loadDocuments);
loadDocuments();
