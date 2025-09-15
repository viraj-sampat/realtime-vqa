document.getElementById('send').onclick = async () => {
  const file = document.getElementById('file').files[0];
  if (!file) return alert('Pick an image');
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch('/infer', { method: 'POST', body: fd });
  const json = await res.json();
  document.getElementById('out').textContent = JSON.stringify(json, null, 2);
};
