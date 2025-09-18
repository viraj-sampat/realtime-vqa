const q = document.getElementById('q');
const askBtn = document.getElementById('ask');
const messages = document.getElementById('messages');
const temperature = document.getElementById('temperature');
const tempVal = document.getElementById('tempVal');
const maxTokens = document.getElementById('maxTokens');
const statusEl = document.getElementById('status');
const promptBtn = document.getElementById('promptFree');

function appendMessage(role, text) {
  if (!text) return;
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.textContent = (role === 'user' ? 'You: ' : role === 'assistant' ? 'Assistant: ' : '') + text;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

function setStatus(text) {
  statusEl.textContent = text || 'Status unavailable';
}

async function refreshState() {
  try {
    const res = await fetch('/detector/state');
    const json = await res.json();
    if (!res.ok) {
      throw new Error(json.error || `HTTP ${res.status}`);
    }
    const pf = json.prompt_free ? 'on' : 'off';
    promptBtn.textContent = `Prompt-free: ${pf}`;
    const detectText = json.detecting && json.detecting.length ? json.detecting.join(', ') : (json.prompt_free ? 'all' : 'idle');
    const trackText = json.segment_enabled ? (json.tracking && json.tracking.length ? json.tracking.join(', ') : 'all') : 'off';
    const parts = [
      `Prompt-free: ${pf}`,
      `Detecting: ${detectText}`,
      `Tracking: ${trackText}`,
      `Detections: ${json.detections ?? 0}`
    ];
    if (json.segmentation_summary) parts.push(json.segmentation_summary);
    setStatus(parts.join(' | '));
  } catch (err) {
    setStatus('Unable to load detector state');
    if (promptBtn.textContent.indexOf('Prompt-free') === -1) {
      promptBtn.textContent = 'Prompt-free: unknown';
    }
  }
}

async function togglePromptFree() {
  promptBtn.disabled = true;
  try {
    const res = await fetch('/detector/prompt_free/toggle', { method: 'POST' });
    const json = await res.json();
    if (!res.ok) {
      throw new Error(json.error || `HTTP ${res.status}`);
    }
    if (json.message) {
      appendMessage('system', json.message);
    } else if (json.status) {
      appendMessage('system', json.status);
    }
  } catch (err) {
    appendMessage('system', `Error toggling prompt-free: ${err.message}`);
  } finally {
    await refreshState();
    promptBtn.disabled = false;
  }
}

async function send() {
  const text = q.value.trim();
  if (!text) return;
  appendMessage('user', text);
  q.value = '';
  q.disabled = true;
  askBtn.disabled = true;
  promptBtn.disabled = true;
  try {
    const payload = {
      question: text,
      max_new_tokens: parseInt(maxTokens.value || '128', 10),
      temperature: parseFloat(temperature.value || '0.8')
    };
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const json = await res.json();
    if (!res.ok) {
      throw new Error(json.error || `HTTP ${res.status}`);
    }
    if (json.answer) appendMessage('assistant', json.answer);
    if (Array.isArray(json.ack) && json.ack.length) {
      appendMessage('system', json.ack.join(' | '));
    }
    if (json.status) setStatus(json.status);
  } catch (e) {
    appendMessage('system', 'Error: ' + e.message);
  } finally {
    await refreshState();
    q.disabled = false;
    askBtn.disabled = false;
    promptBtn.disabled = false;
    q.focus();
  }
}

askBtn.onclick = send;
q.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});

promptBtn.onclick = togglePromptFree;

if (temperature && tempVal) {
  const sync = () => { tempVal.textContent = Number(temperature.value).toFixed(2); };
  temperature.addEventListener('input', sync);
  sync();
}

refreshState();
