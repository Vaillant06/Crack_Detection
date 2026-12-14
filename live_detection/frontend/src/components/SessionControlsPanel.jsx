import React from 'react';
import { formatSessionTiming } from '../utils/formatters.js';

export default function SessionControlsPanel({
  status,
  nowMs,
  saveStatus,
  saveError,
  actionBusy,
  onStartSession,
  onSaveSession,
  onResetSession,
}) {
  const { durationDisplay, sessionStatusText } = formatSessionTiming(status, nowMs);

  return (
    <aside className="side-panel">
      <div className="card current">
        <span className="label">Cracks in current frame</span>
        <strong className="value" id="current">
          {status.current == null ? '—' : status.current}
        </strong>
      </div>
      <div className="card cumulative">
        <span className="label">Cumulative cracks this session</span>
        <strong className="value" id="cumulative">{status.cumulative}</strong>
      </div>
      <div className="card timing">
        <span className="label">Session duration</span>
        <strong className="value" id="duration">{durationDisplay}</strong>
        <span className="session-status" id="session-status">{sessionStatusText}</span>
      </div>
      <button
        className="start"
        id="start"
        type="button"
        disabled={status.active || actionBusy}
        onClick={onStartSession}
      >
        <i className="bi bi-play-circle-fill" aria-hidden="true" /> Start session
      </button>
      <button
        className="save"
        id="save"
        type="button"
        disabled={!status.active || actionBusy}
        onClick={onSaveSession}
      >
        <i className="bi bi-floppy-fill" aria-hidden="true" /> Save and stop session
      </button>
      <button
        className="reset"
        id="reset"
        type="button"
        disabled={!status.active || actionBusy}
        onClick={onResetSession}
      >
        <i className="bi bi-arrow-counterclockwise" aria-hidden="true" /> Reset session
      </button>
      <p
        className={`save-status ${saveError ? 'is-error' : ''}`}
        id="save-status"
        aria-live="polite"
      >
        {saveStatus}
      </p>
    </aside>
  );
}
