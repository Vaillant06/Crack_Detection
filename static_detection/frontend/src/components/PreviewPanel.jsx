function ResultSummary({ result }) {
  return (
    <div className="result-footer">
      <div className="count-summary">
        <span className="count-icon"><i className="bi bi-activity" aria-hidden="true" /></span>
        <div>
          <span>{result.media_type === 'video' ? 'Tracked cracks' : 'Cracks detected'}</span>
          <strong>{result.crack_count}</strong>
        </div>
        {result.frame_count && <small>{result.frame_count.toLocaleString()} frames</small>}
      </div>
      <a className="download-button" href={result.result_url} download>
        <i className="bi bi-download" aria-hidden="true" /> Download result
      </a>
    </div>
  );
}

function MediaPreview({ file, isVideo, preview, result }) {
  if (result?.media_type === 'video') {
    return <video key={result.result_url} src={result.result_url} controls playsInline />;
  }
  if (result) {
    return <img src={result.result_url} alt="Crack detection result with segmentation overlays" />;
  }
  if (preview && isVideo) {
    return <video src={preview} controls muted playsInline />;
  }
  if (preview) {
    return <img src={preview} alt={`Selected image: ${file.name}`} />;
  }
  return (
    <div className="empty-preview">
      <div className="empty-art"><i className="bi bi-image" aria-hidden="true" /><span><i className="bi bi-stars" aria-hidden="true" /></span></div>
      <strong>Your media preview appears here</strong>
      <p>Choose an image or video to start an inspection.</p>
    </div>
  );
}

export default function PreviewPanel({ file, isVideo, preview, result, busy }) {
  return (
    <section className="preview-panel">
      <div className="preview-header">
        <div><p className="eyebrow">02 · RESULTS</p><h3>{result ? 'Detection result' : 'Preview'}</h3></div>
        {result && <span className="complete-pill"><i className="bi bi-check-circle-fill" aria-hidden="true" /> Complete</span>}
      </div>
      <div className="media-stage">
        <MediaPreview file={file} isVideo={isVideo} preview={preview} result={result} />
        {busy && <div className="processing-overlay"><span className="spinner large" /><strong>Analyzing your media</strong><span>Video processing time depends on its length.</span></div>}
      </div>
      {result
        ? <ResultSummary result={result} />
        : <div className="result-footer"><span className="preview-hint"><i className="bi bi-info-circle" aria-hidden="true" /> Annotated output and crack count will appear here.</span></div>}
    </section>
  );
}
