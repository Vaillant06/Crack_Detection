import { useCallback, useEffect, useState } from 'react';
import {
  fetchHistory,
  fetchStatus,
  resetSession,
  saveSession,
  startSession,
} from '../api/captureApi.js';

const INITIAL_STATUS = {
  current: null,
  cumulative: 0,
  active: false,
  started_at: null,
  ended_at: null,
  duration_minutes: null,
};

export function useCaptureDashboard(pollIntervalMs = 500) {
  const [status, setStatus] = useState(INITIAL_STATUS);
  const [history, setHistory] = useState([]);
  const [saveStatus, setSaveStatus] = useState('');
  const [saveError, setSaveError] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const refreshStatus = useCallback(async () => {
    try {
      const counts = await fetchStatus();
      setStatus(counts);
      setNowMs(Date.now());
    } catch {
      setStatus((prev) => ({ ...prev, current: null }));
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const sessions = await fetchHistory();
      setHistory(Array.isArray(sessions) ? sessions : []);
    } catch {
      // Ignore transient polling failures
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    refreshHistory();
    const timer = setInterval(refreshStatus, pollIntervalMs);
    return () => clearInterval(timer);
  }, [pollIntervalMs, refreshStatus, refreshHistory]);

  async function runSessionAction({ pendingMessage, errorPrefix, action, onSuccess }) {
    setActionBusy(true);
    setSaveError(false);
    if (pendingMessage) {
      setSaveStatus(pendingMessage);
    }
    try {
      const result = await action();
      await onSuccess(result);
    } catch (error) {
      setSaveError(true);
      setSaveStatus(`${errorPrefix}: ${error.message}`);
    } finally {
      setActionBusy(false);
    }
  }

  function handleStartSession() {
    return runSessionAction({
      pendingMessage: 'Starting session…',
      errorPrefix: 'Could not start session',
      action: startSession,
      onSuccess: async () => {
        setSaveStatus('Session started. Crack counting is active.');
        await refreshStatus();
      },
    });
  }

  function handleSaveSession() {
    return runSessionAction({
      pendingMessage: 'Saving and stopping session…',
      errorPrefix: 'Could not save session',
      action: saveSession,
      onSuccess: async (session) => {
        setSaveStatus(`Saved session ${session.session_id}`);
        await Promise.all([refreshHistory(), refreshStatus()]);
      },
    });
  }

  function handleResetSession() {
    if (!window.confirm('Stop the active session and reset its count without saving it to history?')) {
      return Promise.resolve();
    }
    return runSessionAction({
      pendingMessage: '',
      errorPrefix: 'Could not reset session',
      action: resetSession,
      onSuccess: async () => {
        setSaveStatus('Session stopped and count reset. No history entry was saved.');
        await refreshStatus();
      },
    });
  }

  return {
    status,
    history,
    nowMs,
    saveStatus,
    saveError,
    actionBusy,
    handleStartSession,
    handleSaveSession,
    handleResetSession,
  };
}
