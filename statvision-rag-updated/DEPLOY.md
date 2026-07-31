# Deploying StatVision-RAG for free

## Why not Streamlit Community Cloud / Render free tier?
This app needs PyTorch, embedding models (BGE-M3, CLIP), Whisper, and a
running **Ollama** LLM server. Streamlit Cloud (~1GB RAM) and Render's free
tier (512MB RAM, no background daemons) can't run that combination. The one
free host that can is **Hugging Face Spaces** (Docker tier: 2 vCPU / 16GB
RAM, free).

Two honest caveats before you deploy:
- **Free Spaces storage is ephemeral.** Uploaded documents and the vector DB
  are wiped whenever the Space sleeps/restarts. Fine for a demo, not for
  permanent storage — add HF's paid persistent storage if you need that.
- **CPU inference is slow.** Expect 20–60s per answer with a small model.
  Vision (graph descriptions via LLaVA) is disabled by default because it's
  too heavy for the free tier — flip `ENABLE_VISION=true` only if you upgrade
  to a bigger Space.

## Step 1 — Push the updated code to GitHub

In your VS Code terminal, from the project root:

```bash
git add .
git commit -m "Redesign UI, add HF Spaces deployment config"
git push origin main
```

If this folder isn't a git repo yet / isn't linked to your existing repo:

```bash
git init
git remote add origin https://github.com/abeerajaved1/statvision-rag.git
git add .
git commit -m "Redesign UI, add HF Spaces deployment config"
git branch -M main
git push -u origin main
```
(If it asks for credentials, use a GitHub Personal Access Token as the
password — GitHub no longer accepts account passwords over HTTPS.)

## Step 2 — Create the Hugging Face Space

1. Go to https://huggingface.co/new-space
2. Pick a name, set **SDK = Docker**, visibility = Public (free), then create it.
3. On the Space's **Files** tab, either:
   - connect it to your GitHub repo (Settings → Repository → link GitHub), or
   - clone the empty Space repo locally and push this project into it:
     ```bash
     git clone https://huggingface.co/spaces/<your-username>/<space-name>
     cd <space-name>
     # copy all project files in, or add the Space as a second remote:
     cd /path/to/statvision-rag
     git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
     git push space main
     ```

## Step 3 — Point the Space at `Dockerfile.hf`

This repo ships two Dockerfiles: `Dockerfile` (full-featured, for your own
server/VPS with docker-compose + full-size Ollama) and `Dockerfile.hf`
(trimmed down: small 1B model, vision off — built for the free tier).

At the very top of the Space's `README.md`, add this YAML block (HF Spaces
reads it as config):

```yaml
---
title: StatVision RAG
emoji: 📊
sdk: docker
dockerfile: Dockerfile.hf
app_port: 8501
---
```

Commit and push — the Space will build automatically. First build takes a
while (installing Ollama + pulling the model), so give it 5–10 minutes.

## Optional: skip Ollama entirely for a faster free deploy

If speed matters more than "fully local," swap `src/generation/llm_client.py`
to call a free hosted API (e.g. Groq's free tier is fast and has a generous
free quota) instead of Ollama. That removes the biggest resource cost and
makes even Streamlit Community Cloud viable. Say the word if you want me to
wire that up instead.
