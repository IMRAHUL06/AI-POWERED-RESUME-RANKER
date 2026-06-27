// ============================================================
// AI Powered Resume Ranker — script.js
// Drag & drop upload + file chip preview + loading overlay
// ============================================================

document.addEventListener("DOMContentLoaded", function () {
  const uploadZone = document.getElementById("uploadZone");
  const fileInput = document.getElementById("resumeInput");
  const fileListEl = document.getElementById("fileList");
  const form = document.getElementById("rankForm");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const jdTextarea = document.getElementById("jobDescription");

  if (!uploadZone || !fileInput) return;

  // Holds the files that will actually be submitted (DataTransfer lets us
  // remove individual files since <input type="file"> FileLists are read-only)
  let currentFiles = new DataTransfer();

  function renderFileList() {
    fileListEl.innerHTML = "";
    Array.from(currentFiles.files).forEach((file, index) => {
      const chip = document.createElement("div");
      chip.className = "file-chip";
      chip.innerHTML =
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">' +
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>' +
        '<polyline points="14 2 14 8 20 8"></polyline></svg>' +
        "<span>" + file.name + "</span>" +
        '<span class="remove-chip" data-index="' + index + '" title="Remove">&times;</span>';
      fileListEl.appendChild(chip);
    });
    fileInput.files = currentFiles.files;
  }

  function addFiles(fileArray) {
    Array.from(fileArray).forEach((file) => {
      if (file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
        currentFiles.items.add(file);
      }
    });
    renderFileList();
  }

  // Click to open file dialog
  uploadZone.addEventListener("click", function (e) {
    if (e.target.classList.contains("remove-chip")) return;
    fileInput.click();
  });

  fileInput.addEventListener("change", function () {
    addFiles(fileInput.files);
  });

  // Drag & drop events
  ["dragenter", "dragover"].forEach((evt) => {
    uploadZone.addEventListener(evt, function (e) {
      e.preventDefault();
      e.stopPropagation();
      uploadZone.classList.add("dragover");
    });
  });

  ["dragleave", "dragend"].forEach((evt) => {
    uploadZone.addEventListener(evt, function (e) {
      e.preventDefault();
      e.stopPropagation();
      uploadZone.classList.remove("dragover");
    });
  });

  uploadZone.addEventListener("drop", function (e) {
    e.preventDefault();
    e.stopPropagation();
    uploadZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length) {
      addFiles(e.dataTransfer.files);
    }
  });

  // Remove a single file chip
  fileListEl.addEventListener("click", function (e) {
    if (e.target.classList.contains("remove-chip")) {
      const idx = parseInt(e.target.getAttribute("data-index"), 10);
      const newDT = new DataTransfer();
      Array.from(currentFiles.files).forEach((file, i) => {
        if (i !== idx) newDT.items.add(file);
      });
      currentFiles = newDT;
      renderFileList();
    }
  });

  // Validate + show loading overlay on submit (full page POST)
  if (form) {
    form.addEventListener("submit", function (e) {
      if (currentFiles.files.length === 0) {
        e.preventDefault();
        alert("Please upload at least one PDF resume.");
        return;
      }
      if (!jdTextarea.value.trim()) {
        e.preventDefault();
        alert("Please enter a job description.");
        return;
      }
      loadingOverlay.classList.add("active");
      // allow the browser to proceed with the normal form submission
    });
  }
});
