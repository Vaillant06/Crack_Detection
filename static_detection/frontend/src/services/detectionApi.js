export async function detectMedia(file, isVideo, settings) {
  const form = new FormData();
  form.append('file', file);
  form.append('confidence', String(Number(settings.confidence) / 100));
  form.append('show_boxes', String(settings.showBoxes));
  form.append('show_masks', String(settings.showMasks));
  form.append('show_confidence', String(settings.showConfidence));
  form.append('show_ids', String(settings.showIds));

  const response = await fetch(`/api/detect/${isVideo ? 'video' : 'image'}`, {
    method: 'POST',
    body: form,
  });
  const body = await response.json();
  if (!response.ok) {
    throw new Error(body.detail || 'Detection could not be completed');
  }
  return body;
}
