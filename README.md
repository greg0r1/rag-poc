# RAG POC

Proof of concept d'un pipeline RAG (Retrieval-Augmented Generation) en Python.
Pose des questions sur un document PDF — le modèle répond en s'appuyant uniquement sur son contenu.

**Stack :** LangChain · ChromaDB · Groq (Llama 3.3 70B) · FastAPI

---

## Prérequis

- Python 3.10+
- Une clé API Groq (gratuite sur [console.groq.com](https://console.groq.com))

---

## Installation

```bash
git clone https://github.com/greg0r1/rag-poc.git
cd rag-poc

python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Copie le fichier d'environnement et renseigne ta clé :

```bash
cp .env.example .env
```

Dans `.env` :

```
GROQ_API_KEY=ta_clé_ici
```

---

## Utilisation

### Mode CLI (terminal interactif)

Place ton PDF dans le dossier racine sous le nom `document.pdf`, puis :

```bash
python main.py
```

L'index est créé automatiquement au premier lancement, puis réutilisé.

### Mode API (FastAPI)

```bash
uvicorn api:app --reload
```

L'API tourne sur `http://localhost:8000`.

| Méthode | Route | Description |
|---------|-------|-------------|
| GET | `/health` | Vérifie si l'index est prêt |
| POST | `/ingest` | Upload un fichier PDF pour l'indexer |
| POST | `/ask` | Pose une question sur le document |

**Exemple — ingérer un PDF :**

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@mon_document.pdf"
```

**Exemple — poser une question :**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "De quoi parle ce document ?"}'
```
