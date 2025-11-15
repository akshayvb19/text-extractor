Below is a **clean, complete, step-by-step installation setup** to get your entire **Document Q&A Pipeline** running in VS Code on macOS with **Ollama + Streamlit + Python**.Everything is included:

* Python installation (if missing)
* Virtual environment creation
* Dependency installation
* Ollama installation + model setup
* Running the app

Just follow each section in order.

---

# ✅ **FULL INSTALLATION SETUP**

Perfect for a fresh Mac or clean VS Code workspace.

---

# 1️⃣ **Check Python installation (macOS)**

Open your VS Code terminal:

```bash
python3 --version
```

If Python is NOT installed (or version < 3.10), install it:

```bash
brew install python
```

---

# 2️⃣ **Create a project folder**

Choose your workspace or desktop:

```bash
mkdir Document_QnA
cd Document_QnA
```

Copy your `app.py` and `requirements.txt` here.

---

# 3️⃣ **Create a virtual environment (recommended)**

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

Your terminal prompt should now show:

```
(venv)
```

---

# 4️⃣ **Upgrade pip**

```bash
python3 -m pip install --upgrade pip
```

---

# 5️⃣ **Create requirements.txt (optional but preferred)**

Create a file named **requirements.txt**:

```
streamlit
ollama
PyPDF2
python-docx
scikit-learn
tiktoken
```

---

# 6️⃣ **Install dependencies**

Option A — If you have requirements.txt:

```bash
pip install -r requirements.txt
```

Option B — Install manually:

```bash
pip install streamlit ollama PyPDF2 python-docx scikit-learn tiktoken
```

---

# 7️⃣ **Install Ollama (macOS)**

If Ollama is not installed:

```bash
brew install ollama
```

Then start the Ollama service:

```bash
ollama serve
```

This runs Ollama on:

```
http://localhost:11434
```

---

# 8️⃣ **Download the AI models you plan to use**

### Install text-only model (LLaMA 2)

```bash
ollama pull llama2
```

### Install vision + text model (LLaVA)

```bash
ollama pull llava
```

Confirm installed models:

```bash
ollama list
```

You should see something like:

```
llama2:latest
llava:latest
```

---

# 9️⃣ **Run the Streamlit Document Q&A App**

Run inside your project folder:

```bash
streamlit run app.py
```

You’ll see:

```
Local URL: http://localhost:8501
```

Open that in your browser.

---

# 🔟 **Upload documents and ask questions**

Supported formats:

* PDF
* DOCX
* TXT

Upload → Chunk → Retrieve → Ask → Get Answer.

---

# 🧪 **Test your models (optional)**

### Test LLaMA 2

```bash
ollama run llama2
```

### Test LLaVA

```bash
ollama run llava
```

Try:

```
What is in this image? ./image.png
```

---

# 🛠️ **Troubleshooting**

### 🔸 pip not found

Use:

```bash
python3 -m pip install ...
```

### 🔸 Port already in use error for Ollama

Check:

```bash
lsof -iTCP:11434 -sTCP:LISTEN
kill <PID>
ollama serve
```

### 🔸 tiktoken install error

Just remove it:

```bash
pip uninstall tiktoken
```

The app will still work (word-based chunking instead of token-based).

---

# 🎉 Final Ready Checklist

| Component                          | Status |
| ---------------------------------- | ------ |
| Python 3 installed                 | ✅      |
| Virtual environment activated      | ✅      |
| Dependencies installed             | ✅      |
| Ollama installed via Homebrew      | ✅      |
| Models pulled (`llama2` / `llava`) | ✅      |
| `app.py` ready                     | ✅      |
| Streamlit UI running               | 🎉     |

---
