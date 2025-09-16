const q = document.getElementById('q');
const askBtn = document.getElementById('ask');
const messages = document.getElementById('messages');
const temperature = document.getElementById('temperature');
const tempVal = document.getElementById('tempVal');
const maxTokens = document.getElementById('maxTokens');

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
