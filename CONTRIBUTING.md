# Contributing

Open an issue for material changes. Include a minimal example, your operating system and relevant tool versions. Use an authored or synthetic reproduction. Keep dataset rows, third-party prediction checkpoints, real-user text, and credentials out of issues and pull requests.

Run the applicable checks before requesting review. Describe any affected ranking ties, edit budgets, split boundaries, or metric denominators. Record new measurements against their actual cohort and seed. Use seed 42 for reproducibility and tune only with validation data.

    python -m pytest -q tests app/backend/tests
    python scripts/check_publication_docs.py
    npm --prefix app/frontend test
    npm --prefix app/frontend run build

See the [setup guide](docs/APPLICATION.md), [reproduction guide](docs/REPRODUCIBILITY.md), and [third-party notices](THIRD_PARTY_NOTICES.md).
