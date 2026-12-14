export default function WorkspaceIntro({ modelReady }) {
  return (
    <section className="intro">
      <div>
        <p className="eyebrow">AI INSPECTION WORKSPACE</p>
        <h2>Upload a surface image or video</h2>
        <p className="intro-copy">Upload crack image or video, review detected cracks, and download the annotated result.</p>
      </div>
      <div className={`model-status ${modelReady === false ? 'unavailable' : ''}`}>
        <span />
        {modelReady === null ? 'Checking model…' : modelReady ? 'Model weights available' : 'Model weights not found'}
      </div>
    </section>
  );
}
