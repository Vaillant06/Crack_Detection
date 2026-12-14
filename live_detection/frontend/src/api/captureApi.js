async function readErrorDetail(response, fallback) {
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    const body = await response.json().catch(() => null);
    if (body?.detail) {
      return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    }
  }
  const text = await response.text().catch(() => '');
  return text || fallback;
}

async function requestJson(url, options, fallbackError) {
  const response = await fetch(url, { cache: 'no-store', ...options });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, fallbackError));
  }
  return response.json();
}

export function fetchStatus() {
  return requestJson('/status', {}, 'Status unavailable');
}

export function fetchHistory() {
  return requestJson('/history', {}, 'Could not load session history');
}

export function fetchSettings() {
  return requestJson('/settings', {}, 'Could not load settings');
}

export function updateSettings(payload) {
  return requestJson(
    '/settings',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    'Failed to update settings',
  );
}

export function startSession() {
  return requestJson('/start-session', { method: 'POST' }, 'Could not start session');
}

export function saveSession() {
  return requestJson('/save-session', { method: 'POST' }, 'Could not save session');
}

export function resetSession() {
  return requestJson('/reset-session', { method: 'POST' }, 'Could not reset session');
}
