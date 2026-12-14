export function formatTimestamp(value) {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function formatSessionTiming(status, nowMs) {
  if (status.active && status.started_at) {
    const elapsedMinutes = Math.max(0, nowMs - new Date(status.started_at).getTime()) / 60000;
    return {
      durationDisplay: `${elapsedMinutes.toFixed(2)} min`,
      sessionStatusText: `Running · started ${formatTimestamp(status.started_at)}`,
    };
  }

  if (status.ended_at) {
    return {
      durationDisplay: `${Number(status.duration_minutes ?? 0).toFixed(2)} min`,
      sessionStatusText: `Stopped · ended ${formatTimestamp(status.ended_at)}`,
    };
  }

  return {
    durationDisplay: '0.00 min',
    sessionStatusText: 'Session not started',
  };
}
