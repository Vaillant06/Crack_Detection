import React, { useEffect, useRef, useState } from 'react';
import { exportHistoryAsCsv } from '../utils/exportHistory.js';
import { formatTimestamp } from '../utils/formatters.js';

const VISIBLE_ROW_LIMIT = 5;

export default function SessionHistoryTable({ history }) {
  const tableRef = useRef(null);
  const [maxHeight, setMaxHeight] = useState(null);

  useEffect(() => {
    function updateScrollHeight() {
      const table = tableRef.current;
      if (!table || history.length <= VISIBLE_ROW_LIMIT) {
        setMaxHeight(null);
        return;
      }

      const thead = table.querySelector('thead');
      const rows = Array.from(table.querySelectorAll('tbody tr')).slice(0, VISIBLE_ROW_LIMIT);
      if (!thead || rows.length < VISIBLE_ROW_LIMIT) {
        setMaxHeight(null);
        return;
      }

      const headerHeight = thead.getBoundingClientRect().height;
      const rowsHeight = rows.reduce((sum, row) => sum + row.getBoundingClientRect().height, 0);
      setMaxHeight(Math.ceil(headerHeight + rowsHeight));
    }

    updateScrollHeight();
    window.addEventListener('resize', updateScrollHeight);
    return () => window.removeEventListener('resize', updateScrollHeight);
  }, [history]);

  return (
    <section className="history">
      <div className="history-header">
        <h2>Saved session history</h2>
        <button
          className="btn btn-outline-secondary export-history"
          id="export-history"
          type="button"
          disabled={history.length === 0}
          onClick={() => exportHistoryAsCsv(history)}
        >
          <i className="bi bi-download" aria-hidden="true" /> Export
        </button>
      </div>
      <div
        className="history-table-scroll"
        style={maxHeight ? { maxHeight: `${maxHeight}px` } : undefined}
      >
        <table ref={tableRef}>
          <thead>
            <tr>
              <th>Session ID</th>
              <th>Start time</th>
              <th>End time</th>
              <th>Duration (minutes)</th>
              <th>Total cracks</th>
            </tr>
          </thead>
          <tbody id="history-body">
            {history.length === 0 ? (
              <tr>
                <td className="empty" colSpan={5}>No saved sessions yet</td>
              </tr>
            ) : (
              history.slice().reverse().map((session) => (
                <tr key={session.session_id}>
                  <td>{session.session_id}</td>
                  <td>{formatTimestamp(session.start_time || session.timestamp)}</td>
                  <td>{formatTimestamp(session.end_time || session.timestamp)}</td>
                  <td>
                    {session.duration_minutes == null
                      ? '—'
                      : Number(session.duration_minutes).toFixed(2)}
                  </td>
                  <td>{session.total_cracks}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
