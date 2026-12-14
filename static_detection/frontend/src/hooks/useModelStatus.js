import { useEffect, useState } from 'react';

export default function useModelStatus() {
  const [ready, setReady] = useState(null);

  useEffect(() => {
    let active = true;
    fetch('/api/health')
      .then(response => {
        if (!response.ok) throw new Error('Health check failed');
        return response.json();
      })
      .then(status => { if (active) setReady(Boolean(status.model_exists)); })
      .catch(() => { if (active) setReady(false); });

    return () => { active = false; };
  }, []);

  return ready;
}
