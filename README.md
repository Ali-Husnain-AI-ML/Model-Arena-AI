# Model Arena AI

An agentic machine-learning experimentation platform for exploring tabular datasets, training and comparing models, and reviewing experiment results from a single interface.

## Project overview

Model Arena AI is designed to help users run repeatable machine-learning experiments without manually building a separate workflow for every dataset. The application brings together a React frontend, a Python backend, machine-learning utilities, agent orchestration, and local experiment history.

## Main capabilities

- Upload a tabular CSV dataset.
- Inspect the dataset and select a target column.
- Prepare data for a machine-learning experiment.
- Train and compare supported classification models.
- Review evaluation metrics and model rankings.
- View saved experiment history.
- Delete an individual experiment or clear the experiment history.
- Use an AI/agent workflow for experiment assistance and recommendations, where configured.

> The exact models and metrics available depend on the implementation and installed dependencies in this project.

## Technology stack

- **Frontend:** React, TypeScript, Vite
- **Backend:** Python, FastAPI
- **Machine learning:** scikit-learn, Pandas, NumPy
- **Agent orchestration:** LangGraph
- **Local LLM runtime:** Ollama
- **Experiment memory:** SQLite

## Requirements

Install the following before running the project:

- Python 3.12 (recommended for this project environment)
- Node.js and npm
- Git
- Ollama, if using the local LLM features

If the project is configured to use Gemma 3 4B through Ollama, download it locally with:

```bash
ollama pull gemma3:4b
```

The Ollama model is a local dependency. **Model weights are not included in this Git repository.**

## Run locally

Open two terminals.

### 1. Start the backend

From the project root:

**Windows PowerShell**
```powershell
$env:MODEL_ARENA_ROOT = (Get-Location).Path
.\start_backend.ps1
```

### 2. Start the frontend

In a second terminal, from the project root:

**Windows PowerShell**
```powershell
.\start_frontend.ps1
```

Open the frontend URL printed by the Vite terminal. The usual Vite development URL is:

```text
http://localhost:5173
```

Keep both terminals running while using the application.

## Project structure

The main folders are expected to include:

```text
Model-Arena-AI/
├── app/                  # Application logic and SQLite memory
├── backend/              # FastAPI backend and API routes
├── frontend/             # React + TypeScript + Vite frontend
├── start_backend.ps1     # Backend startup script
├── start_frontend.ps1    # Frontend startup script
├── .gitignore
└── README.md
```

Additional folders may be present depending on the local setup.

## Experiment history

Experiment history is stored locally in SQLite. The history controls are intended to remove experiment records only. They should not be used to remove uploaded datasets, generated reports, or model files.

## Model and data handling

This repository is intended to contain source code and project documentation, **not large model weights**.

- Do not commit Ollama model files or model cache directories.
- Do not commit trained model binaries or checkpoints.
- Do not commit private datasets or uploaded CSV files.
- Do not commit local virtual environments, secrets, or machine-specific configuration.
- Keep required model dependencies documented so another developer can install them locally.

See `.gitignore` for suggested exclusions. Review the ignore rules and Git's staged-file list before pushing.

## Build the frontend

From the frontend directory:

```bash
npm install
npm run build
```

## Safety before publishing

Before pushing to a public or shared Git repository:

1. Check that `.env` files and API keys are not staged.
2. Check that datasets and generated reports are not staged unless intentionally shared.
3. Check that model weights, checkpoints, and Ollama caches are not staged.
4. Review the files shown by `git status`.
5. Review staged changes with `git diff --cached`.

## License

Add the license required by your project or organization before distributing this repository.
