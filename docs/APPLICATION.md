# Running the local application

Install Python 3.11 or newer and Node.js 22 or newer. The public default is an authored synthetic demo with a small vocabulary. Archived research plots and metrics always describe the original Kaggle experiments. The backend checks artifact identities before serving frozen or reconstructed models.

## Windows with PowerShell

Run from the repository root.

    .\scripts\setup_app.ps1
    .\scripts\start_app.ps1

To stop the two services, run .\scripts\stop_app.ps1. The startup scripts also accept alternate ports.

## Linux or macOS

    python3 -m venv .app-venv
    .app-venv/bin/python -m pip install -r app/backend/requirements.txt
    npm ci --prefix app/frontend
    npm run build --prefix app/frontend
    .app-venv/bin/python scripts/run_app_backend.py --verify
    .app-venv/bin/python scripts/run_app_backend.py

In a second terminal from the root, run:

    npm run dev --prefix app/frontend

Open the [frontend](http://127.0.0.1:5173) and [API documentation](http://127.0.0.1:8765/docs). With a production build present, the backend also serves the [built frontend](http://127.0.0.1:8765/). The backend binds to loopback.

The header language selector switches between English and Arabic and remembers the choice in the browser. Sentence input, examples, and spelling correction use English in either interface language. [Deploy the public demo on Vercel](VERCEL.md)

## Workspace, Model Lab and Research

| Destination | View | Use |
| --- | --- | --- |
| Workspace | Workspace | Type a sentence, select an underlined token, inspect suggestions, and preview a replacement. Isolated word correction is also available. |
| Model Lab | Comparison | Compare M0, M1, and M2 and inspect priors, channel likelihoods, and bigram components. |
| Model Lab | Candidate Explorer | Filter and sort the shared exact candidate pool. |
| Model Lab | Algorithm Visualizer | Inspect the unrestricted distance matrix and replay the shortest edit script. |
| Research | Analytics | Compare archived validation and test results in their original cohorts. |
| Research | Error Analysis | Inspect short scholarly examples and hypotheses. Complete archived sentences and candidate checkpoints are separate research material. |
| Research | Research Notes | Review the dataset, methods, tuning and held-out measurements. |

## API examples

Python, with the API running:

    import json
    from urllib.request import Request, urlopen

    request = Request(
        "http://127.0.0.1:8765/api/correct/context",
        data=json.dumps({"text": "The farm has ten acress of land.", "position": 4}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request) as reply:
        data = json.load(reply)
    print(data["observed"], data["left_context"], data["right_context"], data["top3"]["M2"][0])

The synthetic demo prints the response excerpt:

    acress ten of acres

Token indices are zero-based. Use POST /api/tokenize for UTF-16 spans and valid positions. Its `unknown_indices` array identifies tokens outside the active vocabulary. It is `null` while models are unavailable. POST /api/correct/word accepts a JSON object with a word property, for example {"word":"acress"}. POST /api/explain accepts source and target fields and returns the exact distance and edit steps. Read the OpenAPI specification at the local /openapi.json route.

The editor uses red underlines to flag words outside the active vocabulary. Correct words can be flagged, especially with the small synthetic demo vocabulary. Misspellings that are also valid words require manual selection. Ranking still runs locally for the selected token. To load your own reconstructed models, use the [reproduction guide](REPRODUCIBILITY.md).
