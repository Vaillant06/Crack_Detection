import React from 'react';

export default function Header({ onOpenSettings }) {
  return (
    <header>
      <div className="header-inner">
        <h1>
          <i className="bi bi-bricks" aria-hidden="true" />
          {' '}WallSpect - Live Wall Crack Detection and Segmentation
        </h1>
        <button
          className="btn btn-outline-secondary settings-trigger"
          id="open-settings"
          type="button"
          aria-label="Open detection settings"
          onClick={onOpenSettings}
        >
          <i className="bi bi-gear-fill" aria-hidden="true" /> Settings
        </button>
      </div>
    </header>
  );
}
