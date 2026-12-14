const currentCount = document.querySelector("#current");
const cumulativeCount = document.querySelector("#cumulative");
const durationValue = document.querySelector("#duration");
const sessionStatus = document.querySelector("#session-status");
const historyBody = document.querySelector("#history-body");
const startButton = document.querySelector("#start");
const saveButton = document.querySelector("#save");
const resetButton = document.querySelector("#reset");
const saveStatus = document.querySelector("#save-status");
const settingsButton = document.querySelector("#open-settings");
const settingsModalElement = document.querySelector("#settings-modal");
const settingsModal = window.bootstrap
  ? new bootstrap.Modal(settingsModalElement)
  : null;
const settingsForm = document.querySelector("#settings-form");
const confidenceInput = document.querySelector("#confidence");
const confidenceValue = document.querySelector("#confidence-value");
const boxesInput = document.querySelector("#show-boxes");
const masksInput = document.querySelector("#show-masks");
const showConfidenceInput = document.querySelector("#show-confidence");
const showIdsInput = document.querySelector("#show-ids");
const settingsMessage = document.querySelector("#settings-message");
const applySettingsButton = document.querySelector("#apply-settings");

function showSettings(settings) {
  confidenceInput.value = Math.round(settings.confidence * 100);
  confidenceValue.textContent = `${confidenceInput.value}%`;
  boxesInput.checked = settings.show_boxes;
  masksInput.checked = settings.show_masks;
  showConfidenceInput.checked = settings.show_confidence;
  showIdsInput.checked = settings.show_ids;
}

confidenceInput.addEventListener("input", () => {
  confidenceValue.textContent = `${confidenceInput.value}%`;
});

settingsButton.addEventListener("click", async () => {
  settingsMessage.textContent = "";
  try {
    const response = await fetch("/settings", { cache: "no-store" });
    if (!response.ok) throw new Error("Could not load settings");
    showSettings(await response.json());
  } catch (error) {
    settingsMessage.textContent = error.message;
  }
  if (settingsModal) settingsModal.show();
});

settingsForm.addEventListener("submit", async event => {
  event.preventDefault();
  applySettingsButton.disabled = true;
  settingsMessage.textContent = "Applying settings…";
  try {
    const response = await fetch("/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        confidence: Number(confidenceInput.value) / 100,
        show_boxes: boxesInput.checked,
        show_masks: masksInput.checked,
        show_confidence: showConfidenceInput.checked,
        show_ids: showIdsInput.checked
      })
    });
    if (!response.ok) throw new Error(await response.text());
    showSettings(await response.json());
    settingsMessage.textContent = "Settings applied to the live detector.";
    if (settingsModal) setTimeout(() => settingsModal.hide(), 350);
  } catch (error) {
    settingsMessage.textContent = `Could not apply settings: ${error.message}`;
  } finally {
    applySettingsButton.disabled = false;
  }
});

function formatTimestamp(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

async function updateCounts() {
  try {
    const response = await fetch("/status", { cache: "no-store" });
    const counts = await response.json();
    currentCount.textContent = counts.current;
    cumulativeCount.textContent = counts.cumulative;
    startButton.disabled = counts.active;
    saveButton.disabled = !counts.active;
    resetButton.disabled = !counts.active;

    if (counts.active && counts.started_at) {
      const elapsedMinutes = Math.max(0, Date.now() - new Date(counts.started_at).getTime()) / 60000;
      durationValue.textContent = `${elapsedMinutes.toFixed(2)} min`;
      sessionStatus.textContent = `Running · started ${formatTimestamp(counts.started_at)}`;
    } else if (counts.ended_at) {
      durationValue.textContent = `${Number(counts.duration_minutes).toFixed(2)} min`;
      sessionStatus.textContent = `Stopped · ended ${formatTimestamp(counts.ended_at)}`;
    } else {
      durationValue.textContent = "0.00 min";
      sessionStatus.textContent = "Session not started";
    }
  } catch (_) {
    currentCount.textContent = "—";
  }
}

async function updateHistory() {
  const response = await fetch("/history", { cache: "no-store" });
  const sessions = await response.json();
  historyBody.replaceChildren();

  if (sessions.length === 0) {
    const row = historyBody.insertRow();
    const cell = row.insertCell();
    cell.colSpan = 5;
    cell.className = "empty";
    cell.textContent = "No saved sessions yet";
    return;
  }

  sessions.slice().reverse().forEach(session => {
    const row = historyBody.insertRow();
    row.insertCell().textContent = session.session_id;
    row.insertCell().textContent = formatTimestamp(session.start_time || session.timestamp);
    row.insertCell().textContent = formatTimestamp(session.end_time || session.timestamp);
    row.insertCell().textContent = session.duration_minutes == null
      ? "—"
      : Number(session.duration_minutes).toFixed(2);
    row.insertCell().textContent = session.total_cracks;
  });
}

startButton.addEventListener("click", async () => {
  startButton.disabled = true;
  saveStatus.textContent = "Starting session…";
  try {
    const response = await fetch("/start-session", { method: "POST" });
    if (!response.ok) throw new Error(await response.text());
    saveStatus.textContent = "Session started. Crack counting is active.";
    await updateCounts();
  } catch (error) {
    saveStatus.textContent = `Could not start session: ${error.message}`;
    startButton.disabled = false;
  }
});

saveButton.addEventListener("click", async () => {
  saveButton.disabled = true;
  saveStatus.textContent = "Saving and stopping session…";
  try {
    const response = await fetch("/save-session", { method: "POST" });
    if (!response.ok) throw new Error(await response.text());
    const session = await response.json();
    cumulativeCount.textContent = "0";
    durationValue.textContent = `${Number(session.duration_minutes).toFixed(2)} min`;
    sessionStatus.textContent = `Stopped · ended ${formatTimestamp(session.end_time)}`;
    saveStatus.textContent = `Saved session ${session.session_id}`;
    await updateHistory();
    await updateCounts();
  } catch (error) {
    saveStatus.textContent = `Could not save session: ${error.message}`;
    saveButton.disabled = false;
  }
});

resetButton.addEventListener("click", async () => {
  if (!window.confirm("Stop the active session and reset its count without saving it to history?")) return;
  resetButton.disabled = true;
  try {
    const response = await fetch("/reset-session", { method: "POST" });
    if (!response.ok) throw new Error(await response.text());
    cumulativeCount.textContent = "0";
    saveStatus.textContent = "Session stopped and count reset. No history entry was saved.";
    await updateCounts();
  } catch (error) {
    saveStatus.textContent = `Could not reset session: ${error.message}`;
  }
});

updateCounts();
updateHistory();
setInterval(updateCounts, 500);
