"""
==========================================================================================
 AI CODE ASSISTANT  -  ONE-FILE BUILD (FastAPI + HTML/CSS/JS  ///  Streamlit)
==========================================================================================
 Everything lives in this single file: the FastAPI backend, the embedded HTML/CSS/JS
 frontend (Monaco editor, dark/light theme, streaming, markdown, syntax highlighting),
 AND a full Streamlit edition with the same Gemini-powered features. The file
 auto-detects how it's being run and starts the right one.

 IMPORTANT: the FastAPI/Monaco web edition and the Streamlit edition are two separate
 code paths. When you run this with `streamlit run`, ONLY the Streamlit code path runs
 — fastapi/pydantic are never imported, so you don't need them installed just to use
 the Streamlit edition (and vice versa: running with uvicorn never touches streamlit).

 Features (both editions):
   - Explain / Debug / Optimize / Generate for Python, C++, Java
   - Real-time streaming Gemini responses
   - Per-session chat history with follow-up questions
   - Markdown rendering + syntax highlighting, copy/download, dark/light theme
   - Input validation, error handling

 ------------------------------------------------------------------------------------
 REQUIREMENTS  (save as requirements.txt, or `pip install` these directly)
 ------------------------------------------------------------------------------------
   google-genai==1.2.0            # required by both editions (new unified Gemini SDK)
   python-dotenv==1.0.1            # required by both editions

   # Only needed for the FastAPI/Monaco web edition:
   fastapi==0.111.0
   uvicorn[standard]==0.30.1
   pydantic==2.7.4

   # Only needed for the Streamlit edition:
   streamlit==1.36.0

   NOTE: this file previously used the `google-generativeai` package, which Google has
   fully deprecated and stopped updating. It now uses the actively maintained
   `google-genai` package instead (`pip install google-genai`, imported as
   `from google import genai`). If you have the old package installed, it's fine to
   leave it, but make sure `google-genai` is also installed.

 ------------------------------------------------------------------------------------
 API KEY  (hardcoded directly in this file — no .env needed)
 ------------------------------------------------------------------------------------
   Set GEMINI_API_KEY below (search for "PASTE_YOUR_GEMINI_API_KEY_HERE") to your key
   from https://aistudio.google.com/app/apikey

   GEMINI_MODEL, ALLOWED_ORIGINS, and PORT below can also be edited directly, or still
   overridden via environment variables / a .env file if you prefer.

 ------------------------------------------------------------------------------------
 SETUP
 ------------------------------------------------------------------------------------
   1) pip install google-genai python-dotenv
      # plus, for whichever edition you'll run:
      pip install fastapi "uvicorn[standard]" pydantic     # web edition
      pip install streamlit                                # streamlit edition

   2) Paste your Gemini API key into the GEMINI_API_KEY variable near the top of
      this file (see "API KEY" section above).

   3) run ONE of:

      Web app (FastAPI + Monaco editor UI), open http://localhost:8000
        uvicorn ai_code_assistant:app --reload --port 8000
        (or simply:  python ai_code_assistant.py)

      Streamlit app, open http://localhost:8501
        streamlit run ai_code_assistant.py

   The same file serves both — it detects the Streamlit runtime automatically and
   switches modes accordingly, and only imports the packages that edition needs.
==========================================================================================
"""

import os
import time
import uuid
import json
import logging
from typing import Literal, Optional

# ------------------------------------------------------------------------------------
# Shared configuration (no fastapi / streamlit imports here — keep this section light
# so BOTH editions can load it cheaply and independently)
# ------------------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from google import genai

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ai-code-assistant")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY",'AQ.Ab8RN6Ky--y76DZBjnVOwrBX4Va5p-ySNWzAQrL016negKLhrg')


def has_gemini_key() -> bool:
    return bool(GEMINI_API_KEY) and GEMINI_API_KEY != 'AQ.Ab8RN6Ky--y76DZBjnVOwrBX4Va5p-ySNWzAQrL016negKLhrg'
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
PORT = int(os.getenv("PORT", 8000))

_genai_client: Optional["genai.Client"] = None


def get_genai_client() -> "genai.Client":
    """Lazily builds (and caches) the Gemini client. Raises a clear error if no API key."""
    global _genai_client
    if not has_gemini_key():
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Paste your key into the GEMINI_API_KEY "
            "variable near the top of this file."
        )
    if _genai_client is None:
        _genai_client = genai.Client(api_key=GEMINI_API_KEY)
    return _genai_client


SUPPORTED_LANGUAGES = {"python", "cpp", "java"}
SAMPLES = {
    "python": "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\n\nprint(fib(10))",
    "cpp": "#include <iostream>\nusing namespace std;\n\nint factorial(int n) {\n    if (n == 0) return 1;\n    return n * factorial(n - 1);\n}\n\nint main() {\n    cout << factorial(5) << endl;\n    return 0;\n}",
    "java": "public class Main {\n    static int factorial(int n) {\n        if (n == 0) return 1;\n        return n * factorial(n - 1);\n    }\n    public static void main(String[] args) {\n        System.out.println(factorial(5));\n    }\n}",
}

# In-memory session store shared conceptually by both editions: { session_id: [ {role, text}, ... ] }
SESSIONS: dict[str, list[dict]] = {}


def build_prompt(action: str, language: str, code: str, message: str) -> str:
    """Builds the Gemini prompt for a given action. Shared by both editions."""
    lang_names = {"python": "Python", "cpp": "C++", "java": "Java"}
    lang = lang_names.get(language, language)

    if action == "explain":
        if not code.strip():
            raise ValueError("Code is required for the 'explain' action.")
        return (
            f"You are an expert {lang} engineer. Explain the following {lang} code "
            f"in clear, structured detail: what it does, how it works step by step, "
            f"and any important concepts, patterns, or edge cases involved. "
            f"Use markdown with headings and short code snippets where helpful.\n\n"
            f"```{language}\n{code}\n```"
        )
    if action == "debug":
        if not code.strip():
            raise ValueError("Code is required for the 'debug' action.")
        extra = f"\n\nAdditional context from the user: {message}" if message.strip() else ""
        return (
            f"You are an expert {lang} debugger. Analyze the following {lang} code, "
            f"identify all bugs, logical errors, and potential runtime issues. "
            f"Explain each issue clearly, then provide the fully corrected code in a "
            f"single fenced code block.{extra}\n\n"
            f"```{language}\n{code}\n```"
        )
    if action == "optimize":
        if not code.strip():
            raise ValueError("Code is required for the 'optimize' action.")
        return (
            f"You are an expert {lang} performance engineer. Optimize the following "
            f"{lang} code for performance, readability, and best practices. Explain "
            f"each optimization you make, then provide the improved code in a single "
            f"fenced code block.\n\n"
            f"```{language}\n{code}\n```"
        )
    if action == "generate":
        if not message.strip():
            raise ValueError("A description is required for the 'generate' action.")
        return (
            f"You are an expert {lang} developer. Generate clean, well-commented {lang} "
            f"code for the following request. Provide the code in a single fenced code "
            f"block, followed by a brief explanation.\n\nRequest: {message}"
        )
    return message or "Continue."


def to_genai_history(history: list[dict]) -> list[dict]:
    """Converts our internal [{role, text}, ...] history into google-genai's Content shape."""
    return [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in history]


def stream_gemini_chat(prompt: str, history: list[dict]):
    """
    Shared streaming generator used by both editions.
    Yields text deltas as they arrive, and returns the full text via StopIteration.value
    is not used here (generators can't `return value` and be iterated the same way in
    both async/sync contexts) — instead callers accumulate the yielded deltas themselves.
    """
    client = get_genai_client()
    chat_session = client.chats.create(model=GEMINI_MODEL, history=to_genai_history(history))
    for chunk in chat_session.send_message_stream(prompt):
        text = getattr(chunk, "text", "") or ""
        if text:
            yield text


# ==========================================================================================
# EDITION 1: FastAPI backend + embedded HTML/CSS/JS frontend
# ==========================================================================================
# Everything FastAPI-related is built lazily inside create_fastapi_app(), and this
# function (and its imports) only ever runs when we are NOT inside a Streamlit runtime.
# This guarantees `streamlit run ai_code_assistant.py` never needs fastapi/pydantic
# installed and never accidentally imports them.
# ==========================================================================================

INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI Code Assistant</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/atom-one-dark.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/9.1.6/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.45.0/min/vs/loader.min.js"></script>
<style>
:root{
  --bg:#0f1220; --bg-2:#161a2e; --panel:#1b2036; --panel-2:#222846;
  --border:#2b3155; --text:#e8ebff; --text-dim:#9aa3cf;
  --accent:#7c5cff; --accent-2:#22d3ee; --accent-3:#ff6b9d;
  --success:#2ecc71; --danger:#ff5470; --radius:14px;
  --shadow:0 8px 30px rgba(0,0,0,.35);
}
[data-theme="light"]{
  --bg:#f4f5fb; --bg-2:#ffffff; --panel:#ffffff; --panel-2:#f0f1fb;
  --border:#dfe2f5; --text:#20233d; --text-dim:#5b6188;
  --accent:#6c47ff; --accent-2:#0ea5c4; --accent-3:#e8477e;
  --shadow:0 8px 24px rgba(90,90,150,.12);
}
*{box-sizing:border-box;}
body{margin:0;font-family:'Segoe UI',Inter,system-ui,sans-serif;background:
  radial-gradient(1200px 600px at 10% -10%, rgba(124,92,255,.25), transparent),
  radial-gradient(900px 500px at 110% 10%, rgba(34,211,238,.18), transparent),
  var(--bg); color:var(--text); min-height:100vh; transition:background .3s,color .3s;}
header{display:flex;align-items:center;justify-content:space-between;padding:16px 26px;
  background:linear-gradient(90deg, rgba(124,92,255,.15), rgba(34,211,238,.10));
  border-bottom:1px solid var(--border); position:sticky; top:0; z-index:10; backdrop-filter:blur(10px);}
.brand{display:flex;align-items:center;gap:12px;font-weight:700;font-size:1.25rem;}
.brand .logo{width:38px;height:38px;border-radius:10px;
  background:linear-gradient(135deg,var(--accent),var(--accent-2));
  display:flex;align-items:center;justify-content:center;font-size:1.2rem;box-shadow:var(--shadow);}
.header-actions{display:flex;gap:10px;align-items:center;}
button, select{font-family:inherit;}
.toggle-btn{background:var(--panel-2);border:1px solid var(--border);color:var(--text);
  padding:8px 12px;border-radius:10px;cursor:pointer;transition:.2s;}
.toggle-btn:hover{border-color:var(--accent);}
main{display:grid;grid-template-columns:1.15fr .85fr;gap:18px;padding:20px 26px 30px;
  max-width:1500px;margin:0 auto;}
@media (max-width:980px){ main{grid-template-columns:1fr;} }
.panel{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);
  box-shadow:var(--shadow); display:flex; flex-direction:column; overflow:hidden;}
.panel-head{display:flex;justify-content:space-between;align-items:center;padding:14px 18px;
  border-bottom:1px solid var(--border); gap:10px; flex-wrap:wrap;}
.panel-head h2{margin:0;font-size:1rem;color:var(--text-dim);letter-spacing:.03em;text-transform:uppercase;}
select{background:var(--panel-2);color:var(--text);border:1px solid var(--border);
  border-radius:8px;padding:7px 10px;cursor:pointer;}
#editor{height:420px;border-bottom:1px solid var(--border);}
.action-row{display:flex;gap:10px;flex-wrap:wrap;padding:14px 18px;}
.action-btn{flex:1;min-width:110px;padding:11px 14px;border-radius:10px;border:none;
  cursor:pointer;font-weight:600;color:#fff;transition:transform .15s, box-shadow .15s;
  box-shadow:0 4px 14px rgba(0,0,0,.25);}
.action-btn:hover{transform:translateY(-2px);}
.action-btn:active{transform:translateY(0);}
#btn-explain{background:linear-gradient(135deg,#7c5cff,#5b3df0);}
#btn-debug{background:linear-gradient(135deg,#ff6b9d,#ff3d71);}
#btn-optimize{background:linear-gradient(135deg,#22d3ee,#0ea5c4);}
#btn-generate{background:linear-gradient(135deg,#2ecc71,#18a558);}
.tools-row{display:flex;gap:8px;padding:0 18px 14px;flex-wrap:wrap;}
.tool-btn{background:var(--panel-2);border:1px solid var(--border);color:var(--text-dim);
  padding:8px 12px;border-radius:8px;cursor:pointer;font-size:.85rem;transition:.2s;}
.tool-btn:hover{color:var(--text);border-color:var(--accent);}
.chat-panel{display:flex;flex-direction:column;height:100%;}
#chat-log{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px;
  min-height:300px;max-height:640px;}
.msg{max-width:92%;padding:12px 16px;border-radius:12px;line-height:1.55;font-size:.93rem;
  animation:fadeIn .25s ease;}
@keyframes fadeIn{from{opacity:0;transform:translateY(6px);}to{opacity:1;transform:translateY(0);}}
.msg.user{align-self:flex-end;background:linear-gradient(135deg,var(--accent),#5b3df0);color:#fff;}
.msg.model{align-self:flex-start;background:var(--panel-2);border:1px solid var(--border);}
.msg.model pre{background:#0b0e1a;border-radius:10px;padding:12px;overflow-x:auto;}
[data-theme="light"] .msg.model pre{background:#1e2233;}
.msg.model code{font-size:.85rem;}
.msg.model p{margin:.4em 0;}
.msg-tools{display:flex;gap:8px;margin-top:8px;}
.msg-tools button{background:none;border:1px solid var(--border);color:var(--text-dim);
  padding:4px 9px;border-radius:6px;font-size:.72rem;cursor:pointer;}
.msg-tools button:hover{color:var(--text);border-color:var(--accent);}
.composer{display:flex;gap:10px;padding:14px 18px;border-top:1px solid var(--border);}
.composer textarea{flex:1;resize:none;background:var(--panel-2);border:1px solid var(--border);
  color:var(--text);border-radius:10px;padding:10px 12px;font-size:.9rem;height:46px;}
.composer button{background:linear-gradient(135deg,var(--accent),var(--accent-2));border:none;
  color:#fff;padding:0 20px;border-radius:10px;cursor:pointer;font-weight:600;}
.loading-dots{display:inline-flex;gap:4px;align-items:center;}
.loading-dots span{width:6px;height:6px;background:var(--accent-2);border-radius:50%;
  animation:bounce 1.1s infinite ease-in-out;}
.loading-dots span:nth-child(2){animation-delay:.15s;}
.loading-dots span:nth-child(3){animation-delay:.3s;}
@keyframes bounce{0%,80%,100%{transform:scale(.6);opacity:.5;}40%{transform:scale(1);opacity:1;}}
.badge{font-size:.68rem;padding:2px 8px;border-radius:20px;background:var(--panel-2);
  border:1px solid var(--border);color:var(--text-dim);}
footer{text-align:center;color:var(--text-dim);font-size:.78rem;padding:14px;}
::-webkit-scrollbar{width:8px;} ::-webkit-scrollbar-thumb{background:var(--border);border-radius:8px;}
</style>
</head>
<body data-theme="dark">
<header>
  <div class="brand"><div class="logo">⚡</div> AI Code Assistant <span class="badge">Gemini</span></div>
  <div class="header-actions">
    <button class="toggle-btn" id="clear-btn">🗑 Clear Chat</button>
    <button class="toggle-btn" id="theme-btn">🌙 Dark / ☀️ Light</button>
  </div>
</header>

<main>
  <section class="panel">
    <div class="panel-head">
      <h2>Code Editor</h2>
      <select id="language-select">
        <option value="python">Python</option>
        <option value="cpp">C++</option>
        <option value="java">Java</option>
      </select>
    </div>
    <div id="editor"></div>
    <div class="action-row">
      <button class="action-btn" id="btn-explain">🧠 Explain</button>
      <button class="action-btn" id="btn-debug">🐞 Debug</button>
      <button class="action-btn" id="btn-optimize">🚀 Optimize</button>
      <button class="action-btn" id="btn-generate">✨ Generate</button>
    </div>
    <div class="tools-row">
      <button class="tool-btn" id="copy-code-btn">📋 Copy Code</button>
      <button class="tool-btn" id="download-code-btn">⬇️ Download Code</button>
      <button class="tool-btn" id="sample-btn">🧪 Load Sample</button>
    </div>
  </section>

  <section class="panel chat-panel">
    <div class="panel-head"><h2>Assistant</h2><span class="badge" id="status-badge">Ready</span></div>
    <div id="chat-log"></div>
    <div class="composer">
      <textarea id="user-input" placeholder="Ask a follow-up, or describe code to generate..."></textarea>
      <button id="send-btn">Send</button>
    </div>
  </section>
</main>
<footer>AI Code Assistant · FastAPI + Gemini · Single-file build</footer>

<script>
let editor, sessionId = null, currentLang = "python";

const SAMPLES = {
  python: "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\n\nprint(fib(10))",
  cpp: "#include <iostream>\nusing namespace std;\n\nint factorial(int n) {\n    if (n == 0) return 1;\n    return n * factorial(n - 1);\n}\n\nint main() {\n    cout << factorial(5) << endl;\n    return 0;\n}",
  java: "public class Main {\n    static int factorial(int n) {\n        if (n == 0) return 1;\n        return n * factorial(n - 1);\n    }\n    public static void main(String[] args) {\n        System.out.println(factorial(5));\n    }\n}"
};

require.config({ paths: { vs: 'https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.45.0/min/vs' } });
require(['vs/editor/editor.main'], function () {
  editor = monaco.editor.create(document.getElementById('editor'), {
    value: SAMPLES.python,
    language: 'python',
    theme: 'vs-dark',
    automaticLayout: true,
    fontSize: 14,
    minimap: { enabled: false }
  });
});

const MONACO_LANG = { python: 'python', cpp: 'cpp', java: 'java' };

document.getElementById('language-select').addEventListener('change', (e) => {
  currentLang = e.target.value;
  if (editor) monaco.editor.setModelLanguage(editor.getModel(), MONACO_LANG[currentLang]);
});

document.getElementById('sample-btn').addEventListener('click', () => {
  if (editor) editor.setValue(SAMPLES[currentLang]);
});

document.getElementById('theme-btn').addEventListener('click', () => {
  const body = document.body;
  const next = body.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  body.setAttribute('data-theme', next);
  if (editor) monaco.editor.setTheme(next === 'dark' ? 'vs-dark' : 'vs');
});

document.getElementById('copy-code-btn').addEventListener('click', () => {
  if (!editor) return;
  navigator.clipboard.writeText(editor.getValue());
  flashStatus('Copied!');
});

document.getElementById('download-code-btn').addEventListener('click', () => {
  if (!editor) return;
  const ext = { python: 'py', cpp: 'cpp', java: 'java' }[currentLang];
  const blob = new Blob([editor.getValue()], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `code.${ext}`;
  a.click();
});

document.getElementById('clear-btn').addEventListener('click', async () => {
  if (sessionId) await fetch(`/api/history/${sessionId}`, { method: 'DELETE' });
  document.getElementById('chat-log').innerHTML = '';
});

function flashStatus(text) {
  const badge = document.getElementById('status-badge');
  const old = badge.textContent;
  badge.textContent = text;
  setTimeout(() => badge.textContent = old, 1500);
}

function appendMessage(role, html) {
  const log = document.getElementById('chat-log');
  const div = document.createElement('div');
  div.className = 'msg ' + (role === 'user' ? 'user' : 'model');
  div.innerHTML = html;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function renderMarkdown(text) {
  return marked.parse(text || '');
}

function highlightAll(container) {
  container.querySelectorAll('pre code').forEach((el) => hljs.highlightElement(el));
}

function addMsgTools(container, rawText) {
  const tools = document.createElement('div');
  tools.className = 'msg-tools';
  const copyBtn = document.createElement('button');
  copyBtn.textContent = '📋 Copy';
  copyBtn.onclick = () => navigator.clipboard.writeText(rawText);
  tools.appendChild(copyBtn);
  container.appendChild(tools);
}

async function ensureSession() {
  if (sessionId) return sessionId;
  const res = await fetch('/api/session', { method: 'POST' });
  const data = await res.json();
  sessionId = data.session_id;
  return sessionId;
}

async function sendRequest(action, message) {
  await ensureSession();
  const code = editor ? editor.getValue() : '';
  const badge = document.getElementById('status-badge');
  badge.innerHTML = 'Thinking <span class="loading-dots"><span></span><span></span><span></span></span>';

  let userLabel = message;
  if (!userLabel) {
    userLabel = { explain: 'Explain this code', debug: 'Debug this code', optimize: 'Optimize this code' }[action] || '';
  }
  if (userLabel) appendMessage('user', userLabel);

  const modelDiv = appendMessage('model', '<span class="loading-dots"><span></span><span></span><span></span></span>');
  let fullText = '';

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: sessionId,
        action,
        language: currentLang,
        code: (action === 'explain' || action === 'debug' || action === 'optimize') ? code : '',
        message: message || ''
      })
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || err.error || 'Request failed');
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data:')) continue;
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        const payload = JSON.parse(jsonStr);
        if (payload.error) {
          fullText += `\n\n**Error:** ${payload.error}`;
          modelDiv.innerHTML = renderMarkdown(fullText);
        } else if (payload.delta) {
          fullText += payload.delta;
          modelDiv.innerHTML = renderMarkdown(fullText);
          highlightAll(modelDiv);
        } else if (payload.done) {
          sessionId = payload.session_id || sessionId;
        }
        document.getElementById('chat-log').scrollTop = document.getElementById('chat-log').scrollHeight;
      }
    }
    addMsgTools(modelDiv, fullText);
  } catch (e) {
    modelDiv.innerHTML = renderMarkdown('**Error:** ' + e.message);
  } finally {
    badge.textContent = 'Ready';
  }
}

document.getElementById('btn-explain').addEventListener('click', () => sendRequest('explain'));
document.getElementById('btn-debug').addEventListener('click', () => sendRequest('debug'));
document.getElementById('btn-optimize').addEventListener('click', () => sendRequest('optimize'));
document.getElementById('btn-generate').addEventListener('click', () => {
  const msg = document.getElementById('user-input').value.trim() || 'A simple utility function';
  sendRequest('generate', msg);
  document.getElementById('user-input').value = '';
});

document.getElementById('send-btn').addEventListener('click', () => {
  const input = document.getElementById('user-input');
  const msg = input.value.trim();
  if (!msg) return;
  sendRequest('chat', msg);
  input.value = '';
});

document.getElementById('user-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    document.getElementById('send-btn').click();
  }
});
</script>
</body>
</html>
"""


def create_fastapi_app():
    """
    Builds and returns the FastAPI application. All fastapi/pydantic imports live
    inside this function so they're only ever touched when this function is called
    (i.e. never under `streamlit run`).
    """
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
    from pydantic import BaseModel, Field

    fastapi_app = FastAPI(title="AI Code Assistant", version="1.0.0")

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class ChatRequest(BaseModel):
        session_id: Optional[str] = None
        action: Literal["explain", "debug", "optimize", "generate", "chat"]
        language: Literal["python", "cpp", "java"] = "python"
        code: str = Field(default="", max_length=20000)
        message: str = Field(default="", max_length=4000)

    @fastapi_app.post("/api/session")
    async def create_session():
        session_id = str(uuid.uuid4())
        SESSIONS[session_id] = []
        return {"session_id": session_id}

    @fastapi_app.get("/api/history/{session_id}")
    async def get_history(session_id: str):
        if session_id not in SESSIONS:
            raise HTTPException(404, "Session not found.")
        return {"session_id": session_id, "history": SESSIONS[session_id]}

    @fastapi_app.delete("/api/history/{session_id}")
    async def clear_history(session_id: str):
        SESSIONS[session_id] = []
        return {"status": "cleared"}

    @fastapi_app.post("/api/chat")
    async def chat(req: ChatRequest, request: Request):
        if not has_gemini_key():
            raise HTTPException(500, "Server misconfiguration: GEMINI_API_KEY is not set.")

        session_id = req.session_id or str(uuid.uuid4())
        if session_id not in SESSIONS:
            SESSIONS[session_id] = []

        try:
            prompt = build_prompt(req.action, req.language, req.code, req.message)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            logger.exception("Prompt build failed")
            raise HTTPException(400, f"Invalid request: {e}")

        history = SESSIONS[session_id]

        def event_stream():
            full_text = ""
            try:
                for delta in stream_gemini_chat(prompt, history):
                    full_text += delta
                    yield f"data: {json.dumps({'delta': delta})}\n\n"
                SESSIONS[session_id].append({"role": "user", "text": prompt})
                SESSIONS[session_id].append({"role": "model", "text": full_text})
                yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"
            except Exception as e:
                logger.exception("Gemini streaming error")
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @fastapi_app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"error": "Internal server error."})

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def index():
        return HTMLResponse(content=INDEX_HTML)

    return fastapi_app


# ==========================================================================================
# EDITION 2: Streamlit app (only runs when launched via `streamlit run this_file.py`)
# ==========================================================================================
def run_streamlit_app():
    import streamlit as st

    LANG_KEY = {"Python": "python", "C++": "cpp", "Java": "java"}
    STREAMLIT_SAMPLES = {"Python": SAMPLES["python"], "C++": SAMPLES["cpp"], "Java": SAMPLES["java"]}

    st.set_page_config(page_title="AI Code Assistant", page_icon="⚡", layout="wide")

    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(1200px 600px at 10% -10%, rgba(124,92,255,.20), transparent),
                        radial-gradient(900px 500px at 110% 10%, rgba(34,211,238,.15), transparent),
                        #0f1220;
            color: #e8ebff;
        }
        h1, h2, h3, .stMarkdown, label, p { color: #e8ebff !important; }
        section[data-testid="stSidebar"] { background: #161a2e; border-right: 1px solid #2b3155; }
        .stButton>button {
            background: linear-gradient(135deg, #7c5cff, #5b3df0);
            color: white; border: none; border-radius: 10px; font-weight: 600;
            padding: 0.55rem 1rem; transition: transform .15s;
        }
        .stButton>button:hover { transform: translateY(-2px); }
        .stTextArea textarea, .stTextInput input {
            background: #1b2036 !important; color: #e8ebff !important;
            border: 1px solid #2b3155 !important; border-radius: 10px !important;
        }
        .assistant-bubble { background: #1b2036; border: 1px solid #2b3155; border-radius: 12px;
            padding: 14px 18px; margin-bottom: 10px; }
        .user-bubble { background: linear-gradient(135deg,#7c5cff,#5b3df0); color: white;
            border-radius: 12px; padding: 12px 16px; margin-bottom: 6px; }
        .badge { display:inline-block; font-size: .72rem; padding: 2px 10px; border-radius: 20px;
            background: #222846; border: 1px solid #2b3155; color:#9aa3cf; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "code" not in st.session_state:
        st.session_state.code = STREAMLIT_SAMPLES["Python"]

    with st.sidebar:
        st.markdown("### ⚡ AI Code Assistant")
        st.caption("Gemini-powered · Streamlit edition")
        language = st.selectbox("Language", ["Python", "C++", "Java"])
        if st.button("🧪 Load sample code"):
            st.session_state.code = STREAMLIT_SAMPLES[language]
        if st.button("🗑 Clear chat history"):
            st.session_state.chat_history = []
        st.markdown("---")
        if not has_gemini_key():
            st.error("GEMINI_API_KEY is not set. Paste it into the GEMINI_API_KEY variable near the top of this file.")
        else:
            st.success("Gemini API key loaded.")
        st.caption(f"Model: `{GEMINI_MODEL}`")

    st.markdown("## ⚡ AI Code Assistant <span class='badge'>Gemini</span>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.1, 0.9])

    with col1:
        st.markdown("#### Code Editor")
        code = st.text_area(
            "Your code", value=st.session_state.code, height=380,
            key="code_editor", label_visibility="collapsed",
        )
        st.session_state.code = code

        b1, b2, b3, b4 = st.columns(4)
        action = None
        if b1.button("🧠 Explain", use_container_width=True):
            action = "explain"
        if b2.button("🐞 Debug", use_container_width=True):
            action = "debug"
        if b3.button("🚀 Optimize", use_container_width=True):
            action = "optimize"
        if b4.button("✨ Generate", use_container_width=True):
            action = "generate"

        dcol1, dcol2 = st.columns(2)
        ext = {"Python": "py", "C++": "cpp", "Java": "java"}[language]
        dcol1.download_button("⬇️ Download code", data=code, file_name=f"code.{ext}", use_container_width=True)
        if dcol2.button("📋 Copy hint", use_container_width=True):
            st.info("Select the code above and use Ctrl/Cmd+C to copy.")

    with col2:
        st.markdown("#### Assistant")
        chat_container = st.container(height=460)
        with chat_container:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(f"<div class='user-bubble'>{msg['text']}</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='assistant-bubble'>", unsafe_allow_html=True)
                    st.markdown(msg["text"])
                    st.markdown("</div>", unsafe_allow_html=True)

        user_message = st.text_area(
            "Ask a follow-up or describe code to generate...",
            height=80, key="user_message", label_visibility="collapsed",
        )
        send = st.button("Send", use_container_width=True)

    def stream_and_render(prompt_text, history, placeholder):
        if not has_gemini_key():
            placeholder.error("GEMINI_API_KEY is not set on the server.")
            return "Error: GEMINI_API_KEY not set."
        full_text = ""
        try:
            for delta in stream_gemini_chat(prompt_text, history):
                full_text += delta
                placeholder.markdown(f"<div class='assistant-bubble'>{full_text}▌</div>", unsafe_allow_html=True)
                time.sleep(0.01)
            placeholder.markdown(f"<div class='assistant-bubble'>{full_text}</div>", unsafe_allow_html=True)
        except Exception as e:
            full_text = f"**Error:** {e}"
            placeholder.error(str(e))
        return full_text

    if action:
        try:
            prompt_text = build_prompt(action, LANG_KEY[language], st.session_state.code, user_message)
        except ValueError as e:
            st.error(str(e))
            return
        user_label = {
            "explain": "Explain this code",
            "debug": "Debug this code",
            "optimize": "Optimize this code",
            "generate": user_message.strip() or "Generate code",
        }[action]
        history_snapshot = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "text": user_label})
        with chat_container:
            st.markdown(f"<div class='user-bubble'>{user_label}</div>", unsafe_allow_html=True)
            placeholder = st.empty()
            response_text = stream_and_render(prompt_text, history_snapshot, placeholder)
        st.session_state.chat_history.append({"role": "model", "text": response_text})
        st.rerun()

    if send and user_message.strip():
        prompt_text = build_prompt("chat", LANG_KEY[language], st.session_state.code, user_message)
        history_snapshot = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "text": user_message})
        with chat_container:
            st.markdown(f"<div class='user-bubble'>{user_message}</div>", unsafe_allow_html=True)
            placeholder = st.empty()
            response_text = stream_and_render(prompt_text, history_snapshot, placeholder)
        st.session_state.chat_history.append({"role": "model", "text": response_text})
        st.rerun()

    st.caption("AI Code Assistant · Streamlit + Gemini · Single-file build")


# ==========================================================================================
# Entry point — auto-detects Streamlit vs. direct/uvicorn execution
# ==========================================================================================
def _running_inside_streamlit() -> bool:
    try:
        import streamlit as st
        return st.runtime.exists()
    except Exception:
        return False


app = None  # populated below only when running the FastAPI/uvicorn path

if _running_inside_streamlit():
    # `streamlit run ai_code_assistant.py` — only this branch executes.
    # fastapi/pydantic are never imported.
    run_streamlit_app()
else:
    # `python ai_code_assistant.py` or `uvicorn ai_code_assistant:app` — build the
    # FastAPI app so the `app` module attribute exists for uvicorn to import.
    app = create_fastapi_app()
    fastapi_app = app  # alias, in case uvicorn is pointed at this name instead of "app"
    if __name__ == "__main__":
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=PORT)