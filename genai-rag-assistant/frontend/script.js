const messagesDiv = document.getElementById('messages');
const userInput = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
const loadingDiv = document.getElementById('loading');

let sessionId = localStorage.getItem('rag_sessionId');
if (!sessionId) {
    sessionId = crypto.randomUUID();
    localStorage.setItem('rag_sessionId', sessionId);
}

function addMessage(text, sender) {
    const div = document.createElement('div');
    div.className = `message ${sender}`;
    const span = document.createElement('span');
    span.textContent = text;
    div.appendChild(span);
    messagesDiv.appendChild(div);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
}

async function getErrorMessage(response) {
    try {
        const err = await response.json();
        const detail = err.detail;

        if (typeof detail === 'string') return detail;
        if (detail && typeof detail.message === 'string') return detail.message;
        if (detail && typeof detail.error === 'string') return detail.error;
        if (typeof err.message === 'string') return err.message;
    } catch (error) {
        return `Server error (${response.status})`;
    }

    return `Server error (${response.status})`;
}

async function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;
    addMessage(message, 'user');
    userInput.value = '';
    loadingDiv.style.display = 'block';

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ sessionId, message })
        });
        if (!response.ok) {
            throw new Error(await getErrorMessage(response));
        }
        const data = await response.json();
        addMessage(data.reply, 'assistant');
    } catch (error) {
        addMessage(`Error: ${error.message}`, 'assistant');
    } finally {
        loadingDiv.style.display = 'none';
    }
}

sendBtn.addEventListener('click', sendMessage);
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
});
