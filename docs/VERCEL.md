# Deploy the public demo on Vercel Services

1. Import the `mohammed18salah/SpellContext` GitHub repository into Vercel. Use the repository root as the **Root Directory**.
2. Set the project’s **Framework Preset** to **Services**. Leave the dashboard build and output overrides at their defaults so each service uses the settings in `vercel.json`.
3. Deploy the project. Open `/api/health` and check for `"status": "ready"` and `"model_mode": "demo"`. Open the homepage, switch to **العربية**, and try `I walked acress the street.`. Select the underlined word and run the analysis. M2 should suggest `across`.

The public `frontend` service serves React, its static files, and a Node function. The function handles `/api/*`, `/docs`, and `/openapi.json`, and calls the internal `backend` service through `SPELLCONTEXT_BACKEND_URL`. Vercel injects this URL into the function at runtime. Leave that variable unset in the dashboard and in local environment files. FastAPI uses a small demo vocabulary and published aggregate research assets. [Vercel Services](https://vercel.com/docs/services) · [Reproducibility guide](REPRODUCIBILITY.md)

The frontend build emits its static files and the API function through Vercel's Build Output API. If the homepage loads while `/api/health` returns a platform-level 404, inspect the deployment's build list and check that it contains the frontend API function and the private FastAPI function. [Build Output API](https://vercel.com/docs/build-output-api)

## Local Services test

Install the frontend and Python dependencies from the repository root. Use a root `.venv` for the Python interpreter that the local runner starts. Open that environment before installing the Python dependencies.

```sh
npm ci --prefix app/frontend --include=dev
python -m venv .venv
source .venv/bin/activate
python -m pip install -r app/backend/requirements.txt
npx vercel@latest dev --local
```

In PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` or install with `.\.venv\Scripts\python.exe -m pip install -r app/backend/requirements.txt`.

Open the URL printed by the CLI and check the homepage, `/api/health`, and `/docs`. The local CLI supplies the binding automatically. For the standalone app workflow that uses Vite and Uvicorn, see the [application guide](APPLICATION.md).
