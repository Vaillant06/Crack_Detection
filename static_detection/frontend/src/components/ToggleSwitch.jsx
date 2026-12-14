export default function ToggleSwitch({ label, checked, onChange, icon }) {
  return (
    <label className="toggle-row">
      <span><i className={`bi ${icon}`} aria-hidden="true" />{label}</span>
      <input type="checkbox" checked={checked} onChange={event => onChange(event.target.checked)} />
      <span className="switch" />
    </label>
  );
}
