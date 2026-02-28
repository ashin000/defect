const API_BASE = "http://localhost:8000";

const predictForm = document.getElementById("predictForm");
const imageInput = document.getElementById("imageInput");
const batchIdInput = document.getElementById("batchId");
const confidenceRange = document.getElementById("confidenceRange");
const confidenceValue = document.getElementById("confidenceValue");
const resultImage = document.getElementById("resultImage");
const emptyState = document.getElementById("emptyState");
const detectionList = document.getElementById("detectionList");
const logsTableBody = document.getElementById("logsTableBody");
const statusBadge = document.getElementById("statusBadge");
const downloadCsvBtn = document.getElementById("downloadCsvBtn");

let statsChart;

confidenceRange.addEventListener("input", () => {
  confidenceValue.textContent = Number(confidenceRange.value).toFixed(2);
});

predictForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (!imageInput.files.length) {
    alert("Please upload an image.");
    return;
  }

  const formData = new FormData();
  formData.append("file", imageInput.files[0]);
  formData.append("conf_threshold", confidenceRange.value);
  if (batchIdInput.value.trim()) {
    formData.append("batch_id", batchIdInput.value.trim());
  }

  setStatus("Running", "warning");

  try {
    const response = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorPayload = await response.json();
      throw new Error(errorPayload.detail || "Prediction failed");
    }

    const data = await response.json();
    renderPrediction(data);
    await Promise.all([fetchLogs(), fetchStats()]);
    setStatus("Success", "success");
  } catch (error) {
    console.error(error);
    setStatus("Error", "danger");
    alert(error.message);
  }
});

function renderPrediction(data) {
  resultImage.src = `${API_BASE}${data.image_path}`;
  resultImage.classList.remove("d-none");
  emptyState.classList.add("d-none");

  detectionList.innerHTML = "";
  if (!data.detections.length) {
    detectionList.innerHTML = `<li class="list-group-item">No defects detected</li>`;
    return;
  }

  data.detections.forEach((item) => {
    const li = document.createElement("li");
    li.className = "list-group-item";
    li.textContent = `${item.defect_type} | conf=${item.confidence.toFixed(2)} | bbox=[${item.bounding_box.x1.toFixed(1)}, ${item.bounding_box.y1.toFixed(1)}, ${item.bounding_box.x2.toFixed(1)}, ${item.bounding_box.y2.toFixed(1)}]`;
    detectionList.appendChild(li);
  });
}

async function fetchLogs() {
  const response = await fetch(`${API_BASE}/logs?limit=20`);
  if (!response.ok) {
    throw new Error("Failed to load logs");
  }

  const logs = await response.json();
  logsTableBody.innerHTML = "";

  logs.forEach((log) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${log.id}</td>
      <td>${new Date(log.timestamp).toLocaleString()}</td>
      <td>${log.defect_type}</td>
      <td>${(log.confidence * 100).toFixed(1)}%</td>
      <td><a href="${API_BASE}${log.image_path}" target="_blank">view</a></td>
    `;
    logsTableBody.appendChild(tr);
  });
}

async function fetchStats() {
  const response = await fetch(`${API_BASE}/stats`);
  if (!response.ok) {
    throw new Error("Failed to load stats");
  }

  const stats = await response.json();
  updateChart(stats.defect_frequency || {});
}

function updateChart(defectFrequency) {
  const labels = Object.keys(defectFrequency);
  const values = Object.values(defectFrequency);

  if (statsChart) {
    statsChart.destroy();
  }

  const ctx = document.getElementById("statsChart");
  statsChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Defect Count",
          data: values,
          backgroundColor: "rgba(13,110,253,0.6)",
          borderColor: "rgba(13,110,253,1)",
          borderWidth: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, ticks: { precision: 0 } },
      },
    },
  });
}

function setStatus(text, variant) {
  statusBadge.className = `badge text-bg-${variant}`;
  statusBadge.textContent = text;
}

downloadCsvBtn.addEventListener("click", () => {
  window.open(`${API_BASE}/report.csv`, "_blank");
});

(async function bootstrap() {
  try {
    await Promise.all([fetchLogs(), fetchStats()]);
  } catch (error) {
    console.warn("Dashboard bootstrap warning:", error.message);
  }
})();
