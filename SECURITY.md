# Security Policy

## Scope

The maintained implementation is the `malguard/` package. It performs static file inspection and does not execute analyzed files. The project is an academic triage tool, not an antivirus product or a guarantee that a file is safe.

## Supported code

Security fixes are developed against the default `main` branch. Older research-stage scripts at the repository root may not receive the same maintenance or CI coverage as the maintained package; do not treat them as production-ready.

## Reporting a vulnerability

Please do not publish exploitable details in a public issue. If GitHub private vulnerability reporting is enabled for this repository, use the repository's **Security → Advisories → Report a vulnerability** flow. Otherwise, contact the repository owner privately through their GitHub profile and include:
- affected commit or file;
- impact and prerequisites;
- a minimal, non-destructive reproduction;
- suggested mitigation, if known.

Do not attach real malware, credentials, private data, or weaponized proof-of-concept files.

## Safe handling notes

- Never execute uploaded or analyzed files.
- Use only files and datasets you are authorized to inspect.
- Treat model bundles as trusted local artifacts only. The current model format uses Joblib, which is pickle-based and can execute code when loading an untrusted bundle. Do not load model files from unknown sources.
- A "Benign-like" prediction is not proof of safety.
- Report parser failures and incomplete scans as inconclusive; do not interpret missing evidence as a clean result.
