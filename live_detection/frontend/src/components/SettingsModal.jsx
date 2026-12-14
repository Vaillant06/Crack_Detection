import React, { useEffect, useRef, useState } from 'react';
import { fetchSettings, updateSettings } from '../api/captureApi.js';

const DEFAULT_FORM = {
  confidence: 50,
  showBoxes: true,
  showMasks: true,
  showConfidence: true,
  showIds: true,
};

const SETTING_SWITCHES = [
  { key: 'showBoxes', id: 'show-boxes', label: 'Show detection boxes', spacing: '' },
  { key: 'showMasks', id: 'show-masks', label: 'Show segmentation masks', spacing: 'mt-3' },
  { key: 'showConfidence', id: 'show-confidence', label: 'Show confidence values', spacing: 'mt-3' },
  { key: 'showIds', id: 'show-ids', label: 'Show crack IDs', spacing: 'mt-3' },
];

function fromApiSettings(settings) {
  return {
    confidence: Math.round(settings.confidence * 100),
    showBoxes: Boolean(settings.show_boxes),
    showMasks: Boolean(settings.show_masks),
    showConfidence: Boolean(settings.show_confidence),
    showIds: Boolean(settings.show_ids),
  };
}

export default function SettingsModal({ isOpen, onClose }) {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [message, setMessage] = useState('');
  const [isError, setIsError] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const isSubmittingRef = useRef(false);
  const closeTimerRef = useRef(null);

  useEffect(() => {
    if (!isOpen) return undefined;

    let cancelled = false;
    setMessage('');
    setIsError(false);

    fetchSettings()
      .then((loaded) => {
        if (!cancelled) {
          setForm(fromApiSettings(loaded));
        }
      })
      .catch((error) => {
        if (!cancelled) {
          setIsError(true);
          setMessage(error.message || 'Could not load settings');
        }
      });

    function handleKeyDown(event) {
      if (event.key === 'Escape' && !isSubmittingRef.current) {
        onClose();
      }
    }

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      cancelled = true;
      window.removeEventListener('keydown', handleKeyDown);
      if (closeTimerRef.current) {
        clearTimeout(closeTimerRef.current);
        closeTimerRef.current = null;
      }
    };
  }, [isOpen, onClose]);

  if (!isOpen) {
    return null;
  }

  async function handleSubmit(event) {
    event.preventDefault();
    isSubmittingRef.current = true;
    setIsSubmitting(true);
    setIsError(false);
    setMessage('Applying settings…');

    try {
      const updated = await updateSettings({
        confidence: Number(form.confidence) / 100,
        show_boxes: form.showBoxes,
        show_masks: form.showMasks,
        show_confidence: form.showConfidence,
        show_ids: form.showIds,
      });
      setForm(fromApiSettings(updated));
      setMessage('Settings applied to the live detector.');
      closeTimerRef.current = setTimeout(() => {
        closeTimerRef.current = null;
        onClose();
      }, 350);
    } catch (error) {
      setIsError(true);
      setMessage(`Could not apply settings: ${error.message}`);
    } finally {
      isSubmittingRef.current = false;
      setIsSubmitting(false);
    }
  }

  return (
    <div
      className="modal fade show d-block settings-modal-backdrop"
      id="settings-modal"
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-title"
      data-bs-theme="light"
      onClick={(event) => {
        if (event.target === event.currentTarget && !isSubmitting) {
          onClose();
        }
      }}
    >
      <div className="modal-dialog modal-dialog-centered">
        <div className="modal-content settings-modal-content">
          <form id="settings-form" onSubmit={handleSubmit}>
            <div className="modal-header">
              <h2 className="modal-title fs-5" id="settings-title">Detection settings</h2>
              <button
                type="button"
                className="btn-close"
                aria-label="Close"
                onClick={onClose}
                disabled={isSubmitting}
              />
            </div>
            <div className="modal-body">
              <div className="confidence-row">
                <label className="form-label" htmlFor="confidence">Confidence level</label>
                <output id="confidence-value" htmlFor="confidence">{form.confidence}%</output>
              </div>
              <input
                className="form-range"
                id="confidence"
                type="range"
                min={1}
                max={99}
                step={1}
                value={form.confidence}
                onChange={(event) =>
                  setForm((prev) => ({ ...prev, confidence: Number(event.target.value) }))
                }
              />
              <p className="settings-help">Detections below this confidence are hidden and not counted.</p>
              <hr />
              {SETTING_SWITCHES.map(({ key, id, label, spacing }) => (
                <div className={`form-check form-switch ${spacing}`.trim()} key={id}>
                  <input
                    className="form-check-input"
                    type="checkbox"
                    role="switch"
                    id={id}
                    checked={form[key]}
                    onChange={(event) =>
                      setForm((prev) => ({ ...prev, [key]: event.target.checked }))
                    }
                  />
                  <label className="form-check-label" htmlFor={id}>{label}</label>
                </div>
              ))}
              <p
                className={`settings-message ${isError ? 'is-error' : ''}`}
                id="settings-message"
                aria-live="polite"
              >
                {message}
              </p>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={onClose}
                disabled={isSubmitting}
              >
                <i className="bi bi-x-lg" aria-hidden="true" /> Cancel
              </button>
              <button
                type="submit"
                className="btn btn-primary"
                id="apply-settings"
                disabled={isSubmitting}
              >
                <i className="bi bi-check2-circle" aria-hidden="true" /> Apply settings
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
