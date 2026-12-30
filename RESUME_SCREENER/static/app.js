const form = document.getElementById("screener-form");
const tabs = document.querySelectorAll(".tab");
const filePanel = document.getElementById("file-panel");
const textPanel = document.getElementById("text-panel");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("resume-file");
const dropzoneTitle = document.getElementById("dropzone-title");
const dropzoneMeta = document.getElementById("dropzone-meta");
const resumeText = document.getElementById("resume-text");
const submitBtn = document.getElementById("submit-btn");
const errorBox = document.getElementById("error-message");
const resultBox = document.getElementById("result-box");
const resultCategory = document.getElementById("result-category");
const resultMeta = document.getElementById("result-meta");

let mode = "file";
let selectedFile = null;

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function setFile(file) {
  if (!file) return;
  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".pdf") && !lower.endsWith(".txt")) {
    showError("Please choose a .pdf or .txt file.");
    return;
  }
  selectedFile = file;
  dropzoneTitle.textContent = file.name;
  dropzoneMeta.textContent = `${(file.size / 1024).toFixed(1)} KB · click to replace`;
  showError("");
}

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    mode = tab.dataset.mode;
    tabs.forEach((t) => t.classList.toggle("active", t === tab));
    filePanel.hidden = mode !== "file";
    textPanel.hidden = mode !== "text";
    showError("");
    resultBox.hidden = true;
  });
});

fileInput.addEventListener("change", (event) => setFile(event.target.files[0]));

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  setFile(event.dataTransfer.files[0]);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("");
  resultBox.hidden = true;

  const formData = new FormData();
  if (mode === "file") {
    if (!selectedFile) {
      showError("Please select a PDF or TXT resume first.");
      return;
    }
    formData.append("file", selectedFile);
  } else {
    const text = resumeText.value.trim();
    if (!text) {
      showError("Please paste some resume text first.");
      return;
    }
    formData.append("text", text);
  }

  submitBtn.disabled = true;
  submitBtn.textContent = "Classifying...";

  try {
    const response = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Classification failed.");
    }
    resultCategory.textContent = data.category;
    resultMeta.textContent = `Source: ${data.source} · ${data.word_count} words`;
    resultBox.hidden = false;
  } catch (err) {
    showError(err.message || "Could not connect to the server.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Classify resume";
  }
});
