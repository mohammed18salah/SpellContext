# Deploy the public demo on Vercel

1. In Vercel, select **Add New → Project** and import the `mohammed18salah/SpellContext` GitHub repository.
2. Use `main` as the production branch and leave the **Root Directory** at the repository root. Use the **FastAPI** preset. The checked-in configuration sets the frontend build command and Python 3.13.
3. Leave the dashboard build and output overrides at their defaults. Enable **Automatically expose System Environment Variables**. The server uses the Vercel deployment and production hostnames to validate requests. For a custom domain, add its hostname in `SPELLCONTEXT_DEPLOY_HOSTS`. Use a comma-separated list for multiple hostnames, without a scheme or path.
4. Deploy the project, then open its root page. Switch the interface to **العربية** and try the English sentence `I walked acress the street.`. The editor should underline `acress`. After selecting it and running the analysis, M2 should suggest `across`. Open `/api/health` on the same deployment and check that `status` is `ready` and `model_mode` is `demo`.

The production build uses the committed npm lockfile and serves the React frontend, FastAPI, and the interactive API documentation at `/docs` from the same URL. The hosted entrypoint uses the project-authored demo vocabulary and previously published aggregate research assets. This hosted vocabulary is deliberately small. Local reconstruction instructions are in the [reproducibility guide](REPRODUCIBILITY.md).

[FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi) · [Vercel system environment variables](https://vercel.com/docs/environment-variables/system-environment-variables)
