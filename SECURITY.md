# Security policy

CiteDocs is a portfolio project, but security reports are welcome.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private reporting instead:
open the **Security** tab of this repository and choose **Report a vulnerability**. Include what
you found, how to reproduce it, and which version or commit you tested.

You can expect a first reply within about a week.

## Scope and known limits

- The service has no authentication, and its rate limiter is in memory and per process, so it is
  not meant to be exposed to the public internet as it is.
- `GROQ_API_KEY` is read from the environment or a git-ignored `.env`. Never commit it. If a key is
  ever exposed, revoke it at console.groq.com and create a new one.
- Answers come only from the pages in `data/docs/`. Treat those files as trusted input: text inside
  them is sent to the language model.
