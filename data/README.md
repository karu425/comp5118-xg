# Data layout

Raw StatsBomb data remain in a separate, read-only checkout. Obtain them from the [official repository](https://github.com/statsbomb/open-data); read its README and license before use or publication. Do not upload raw data or a complete derived shot table to this project.

- `manifests/`: version small competition/season selections, match IDs, split membership, and source revision metadata here once they exist.
- `processed/`: locally generated shot tables; contents are ignored by Git.

The current local checkout is `/Users/karu/Documents/GitHub/open-data`. Each teammate may use a different path. Future pipeline commands must accept a configurable data root; no data pipeline or data-root loader exists yet.

When experiments are implemented, record the data checkout's Git revision and any local changes, the chosen matches, and filtering rules. Shared analysis must follow StatsBomb's attribution, logo, and non-commercial requirements. A code license does not grant redistribution rights to the data.
