import DetectionSettings from './DetectionSettings.jsx';

const ACCEPTED_MEDIA = 'image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm';

export default function UploadPanel({ file, isVideo, settings, busy, error, onFileChange, onSettingChange, onSubmit }) {
  function handleDrop(event) {
    event.preventDefault();
    onFileChange(event.dataTransfer.files?.[0]);
  }

  return (
    <form className="control-panel" onSubmit={onSubmit}>
      <div className="section-heading">
        <span className="step">01</span>
        <div><h3>Choose media</h3><p>JPG, PNG, WEBP, MP4, MOV, AVI, MKV</p></div>
      </div>
      <label
        className={`dropzone ${file ? 'has-file' : ''}`}
        htmlFor="media-file"
        onDragOver={event => event.preventDefault()}
        onDrop={handleDrop}
      >
        <input id="media-file" type="file" accept={ACCEPTED_MEDIA} onChange={event => onFileChange(event.target.files?.[0])} />
        <span className="upload-icon"><i className={`bi ${file ? (isVideo ? 'bi-film' : 'bi-image') : 'bi-cloud-arrow-up'}`} aria-hidden="true" /></span>
        <strong>{file ? file.name : 'Drop a file here or browse'}</strong>
        <span>{file ? `${(file.size / 1024 / 1024).toFixed(1)} MB · ${isVideo ? 'Video' : 'Image'}` : 'Maximum file size 100 MB'}</span>
        {file && <span className="change-file">Choose another file</span>}
      </label>

      <DetectionSettings settings={settings} onChange={onSettingChange} />

      <button className="analyze-button" type="submit" disabled={!file || busy}>
        {busy ? <><span className="spinner" /> Processing media…</> : <><i className="bi bi-stars" aria-hidden="true" /> Analyze {isVideo ? 'video' : 'image'}</>}
      </button>
      <p className="privacy-note"><i className="bi bi-shield-check" aria-hidden="true" /> Uploaded source files are removed after processing.</p>
      {error && <div className="error-message" role="alert">{error}</div>}
    </form>
  );
}
