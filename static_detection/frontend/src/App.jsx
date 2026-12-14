import { useState } from 'react';
import BrandHeader from './components/BrandHeader.jsx';
import WorkspaceIntro from './components/WorkspaceIntro.jsx';
import UploadPanel from './components/UploadPanel.jsx';
import PreviewPanel from './components/PreviewPanel.jsx';
import useMediaSelection from './hooks/useMediaSelection.js';
import useModelStatus from './hooks/useModelStatus.js';
import { detectMedia } from './services/detectionApi.js';

const DEFAULT_SETTINGS = {
  confidence: 50,
  showBoxes: true,
  showMasks: true,
  showConfidence: true,
  showIds: true,
};

export default function App() {
  const { file, preview, isVideo, selectFile } = useMediaSelection();
  const modelReady = useModelStatus();
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  function handleFileChange(nextFile) {
    if (!nextFile) return;
    selectFile(nextFile);
    setResult(null);
    setError('');
  }

  function updateSetting(name, value) {
    setSettings(current => ({ ...current, [name]: value }));
  }

  async function handleAnalyze(event) {
    event.preventDefault();
    if (!file) return;

    setBusy(true);
    setError('');
    setResult(null);
    try {
      setResult(await detectMedia(file, isVideo, settings));
    } catch (err) {
      setError(err.message || 'Detection failed. Check the server and try again.');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app-shell">
      <BrandHeader />
      <main className="page-content">
        <WorkspaceIntro modelReady={modelReady} />
        <div className="workspace">
          <UploadPanel
            file={file}
            isVideo={isVideo}
            settings={settings}
            busy={busy}
            error={error}
            onFileChange={handleFileChange}
            onSettingChange={updateSetting}
            onSubmit={handleAnalyze}
          />
          <PreviewPanel file={file} isVideo={isVideo} preview={preview} result={result} busy={busy} />
        </div>
        <footer>WallSpect · Wall Crack detection and segmentation</footer>
      </main>
    </div>
  );
}
