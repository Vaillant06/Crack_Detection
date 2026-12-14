import { useEffect, useState } from 'react';

const VIDEO_EXTENSIONS = /\.(mp4|mov|avi|mkv|webm)$/i;

export default function useMediaSelection() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const isVideo = Boolean(file && (file.type.startsWith('video/') || VIDEO_EXTENSIONS.test(file.name)));

  useEffect(() => {
    if (!file) {
      setPreview('');
      return undefined;
    }
    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  return { file, preview, isVideo, selectFile: setFile };
}
