import { formatTimestamp } from './formatters.js';

function escapeCsvCell(value) {
  const text = value == null ? '' : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function exportHistoryAsCsv(history) {
  if (!Array.isArray(history) || history.length === 0) return;

  const headers = [
    'Session ID',
    'Start time',
    'End time',
    'Duration (minutes)',
    'Total cracks',
  ];

  const rows = history.slice().reverse().map((session) => [
    session.session_id,
    formatTimestamp(session.start_time || session.timestamp),
    formatTimestamp(session.end_time || session.timestamp),
    session.duration_minutes == null ? '—' : Number(session.duration_minutes).toFixed(2),
    session.total_cracks,
  ]);

  const csvContent = [headers, ...rows]
    .map((row) => row.map(escapeCsvCell).join(','))
    .join('\r\n');

  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'wallspect-session-history.csv';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
