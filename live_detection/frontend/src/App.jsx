import React, { useCallback, useState } from 'react';
import Footer from './components/Footer.jsx';
import Header from './components/Header.jsx';
import SessionControlsPanel from './components/SessionControlsPanel.jsx';
import SessionHistoryTable from './components/SessionHistoryTable.jsx';
import SettingsModal from './components/SettingsModal.jsx';
import VideoStreamPanel from './components/VideoStreamPanel.jsx';
import { useCaptureDashboard } from './hooks/useCaptureDashboard.js';

export default function App() {
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const {
    status,
    history,
    nowMs,
    saveStatus,
    saveError,
    actionBusy,
    handleStartSession,
    handleSaveSession,
    handleResetSession,
  } = useCaptureDashboard();

  const handleCloseSettings = useCallback(() => setIsSettingsOpen(false), []);

  return (
    <div className="app-shell">
      <Header onOpenSettings={() => setIsSettingsOpen(true)} />

      <main>
        <section className="layout">
          <VideoStreamPanel />
          <SessionControlsPanel
            status={status}
            nowMs={nowMs}
            saveStatus={saveStatus}
            saveError={saveError}
            actionBusy={actionBusy}
            onStartSession={handleStartSession}
            onSaveSession={handleSaveSession}
            onResetSession={handleResetSession}
          />
        </section>

        <SessionHistoryTable history={history} />
      </main>

      <Footer />

      <SettingsModal isOpen={isSettingsOpen} onClose={handleCloseSettings} />
    </div>
  );
}
