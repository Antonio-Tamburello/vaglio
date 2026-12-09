# Security

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting
(**Security → Report a vulnerability** on the repository page). You will get an answer within a
few days.

## What Vaglio does to stay safe

- Secrets live only in environment variables; `.env` is ignored by git and blocked for AI tools.
- The only documents are public EU law; no personal or company data is processed or stored.
- Dependencies are locked (`uv.lock`) and new releases are ignored until they are a few weeks
  old (`exclude-newer`); Dependabot proposes updates weekly.
- Documents and answers are untrusted input: they are passed to models as delimited data, never
  as instructions.
