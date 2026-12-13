    const currentCount = document.querySelector("#current");
    const cumulativeCount = document.querySelector("#cumulative");
    const historyBody = document.querySelector("#history-body");
    const saveButton = document.querySelector("#save");
    const resetButton = document.querySelector("#reset");
    const saveStatus = document.querySelector("#save-status");

    async function updateCounts() {
      try {
        const response = await fetch("/status", { cache: "no-store" });
        const counts = await response.json();
        currentCount.textContent = counts.current;
        cumulativeCount.textContent = counts.cumulative;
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
        cell.colSpan = 3;
        cell.className = "empty";
        cell.textContent = "No saved sessions yet";
        return;
      }
      sessions.slice().reverse().forEach(session => {
        const row = historyBody.insertRow();
        row.insertCell().textContent = session.session_id;
        row.insertCell().textContent = session.timestamp;
        row.insertCell().textContent = session.total_cracks;
      });
    }

    saveButton.addEventListener("click", async () => {
      saveButton.disabled = true;
      saveStatus.textContent = "Saving session…";
      try {
        const response = await fetch("/save-session", { method: "POST" });
        const session = await response.json();
        cumulativeCount.textContent = "0";
        saveStatus.textContent = `Saved session ${session.session_id}`;
        await updateHistory();
      } catch (_) {
        saveStatus.textContent = "Could not save session";
      } finally {
        saveButton.disabled = false;
      }
    });

    resetButton.addEventListener("click", async () => {
      if (!window.confirm("Reset the cumulative count without saving it to history?")) return;
      resetButton.disabled = true;
      try {
        const response = await fetch("/reset-session", { method: "POST" });
        if (!response.ok) throw new Error("Reset failed");
        cumulativeCount.textContent = "0";
        saveStatus.textContent = "Session count reset; no history row was saved.";
      } catch (_) {
        saveStatus.textContent = "Could not reset session";
      } finally {
        resetButton.disabled = false;
      }
    });

    updateCounts();
    updateHistory();
    setInterval(updateCounts, 500);