import ToggleSwitch from './ToggleSwitch.jsx';

export default function DetectionSettings({ settings, onChange }) {
  return (
    <>
      <div className="section-heading settings-heading">
        <span className="step">02</span>
        <div><h3>Detection settings</h3><p>Adjust what appears in the result</p></div>
      </div>
      <div className="confidence-setting">
        <label htmlFor="confidence">Confidence threshold</label>
        <output>{settings.confidence}%</output>
      </div>
      <input
        id="confidence"
        className="range"
        type="range"
        min="1"
        max="99"
        value={settings.confidence}
        onChange={event => onChange('confidence', Number(event.target.value))}
      />
      <p className="helper-text">Detections below this value are filtered out.</p>
      <div className="toggle-list">
        <ToggleSwitch label="Detection boxes" checked={settings.showBoxes} onChange={value => onChange('showBoxes', value)} icon="bi-bounding-box" />
        <ToggleSwitch label="Segmentation masks" checked={settings.showMasks} onChange={value => onChange('showMasks', value)} icon="bi-palette" />
        <ToggleSwitch label="Confidence values" checked={settings.showConfidence} onChange={value => onChange('showConfidence', value)} icon="bi-percent" />
        <ToggleSwitch label="Crack IDs" checked={settings.showIds} onChange={value => onChange('showIds', value)} icon="bi-hash" />
      </div>
    </>
  );
}
