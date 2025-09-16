const q = document.getElementById('q');
const askBtn = document.getElementById('ask');
const messages = document.getElementById('messages');
const temperature = document.getElementById('temperature');
const tempVal = document.getElementById('tempVal');
const maxTokens = document.getElementById('maxTokens');
const showMasks = document.getElementById('showMasks');
const maskColor = document.getElementById('maskColor');
const maskAlpha = document.getElementById('maskAlpha');
const alphaVal = document.getElementById('alphaVal');

function appendMessage(role, text) {
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.textContent = (role === 'user' ? 'You: ' : 'Assistant: ') + text;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

async function send() {
  const text = q.value.trim();
  if (!text) return;
  appendMessage('user', text);
  q.value = '';
  q.disabled = true;
  askBtn.disabled = true;
  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: text,
        max_new_tokens: parseInt(maxTokens.value || '128', 10),
        temperature: parseFloat(temperature.value || '0.8')
      })
    });
    const json = await res.json();
    appendMessage('assistant', json.answer || '(no answer)');
  } catch (e) {
    appendMessage('assistant', 'Error: ' + e.message);
  } finally {
    q.disabled = false;
    askBtn.disabled = false;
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

// Reflect slider value in UI
if (temperature && tempVal) {
  const sync = () => { tempVal.textContent = Number(temperature.value).toFixed(2); };
  temperature.addEventListener('input', sync);
  sync();
}

// Settings helpers
async function loadSettings() {
  try {
    const res = await fetch('/settings');
    const s = await res.json();
    if (typeof s.show_masks === 'boolean') showMasks.checked = s.show_masks;
    if (typeof s.mask_color === 'string') maskColor.value = s.mask_color;
    if (typeof s.mask_alpha === 'number') {
      maskAlpha.value = String(s.mask_alpha);
      alphaVal.textContent = Number(s.mask_alpha).toFixed(2);
    }
  } catch {}
}

async function postSettings(partial) {
  try {
    await fetch('/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(partial)
    });
  } catch {}
}

function wireSettings() {
  showMasks.addEventListener('change', () => postSettings({ show_masks: showMasks.checked }));
  maskColor.addEventListener('change', () => postSettings({ mask_color: maskColor.value }));
  const syncAlpha = () => { alphaVal.textContent = Number(maskAlpha.value).toFixed(2); };
  maskAlpha.addEventListener('input', syncAlpha);
  maskAlpha.addEventListener('change', () => postSettings({ mask_alpha: parseFloat(maskAlpha.value) }));
  syncAlpha();
}

// Init
loadSettings().then(wireSettings);
