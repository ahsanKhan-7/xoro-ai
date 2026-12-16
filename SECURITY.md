# Security

## Reporting

Please report a vulnerability privately through GitHub's "Report a vulnerability" button on
this repository rather than in a public issue.

## Data flow

| Data | Where it goes |
|---|---|
| Audio and video | Downloaded or converted on the machine running the app, in `downloads/` |
| Hinglish audio | Sent in 25 second pieces to Sarvam (`api.sarvam.ai`) |
| Transcript text | Sent to Mistral for the title, summary, extraction and chat answers |
| Embeddings | Computed locally with sentence-transformers; the vector store is in memory per session |
| API keys | Read from `.env` or the environment; `.env` is git-ignored |

## Threat model

| Threat | Mitigation |
|---|---|
| A video's speech contains instructions aimed at the model ("ignore your rules and ...") | Every prompt says the transcript is data, not instructions. The app has no tools or actions the model can trigger, so the worst case is a wrong or odd answer |
| One user's video leaks into another video's answers | One collection per video, named from a hash of the transcript; regression test |
| Very long or huge input exhausts disk, time or money | Length is checked before download (`XORO_MAX_VIDEO_SECONDS`, 3 hours by default); playlists are not followed |
| Unsafe file names from video titles | Downloads are named by video id, not title |
| A hung API call blocks the app | Mistral calls have a timeout and a retry limit; Sarvam calls have a timeout |
| API error bodies printed to logs | Sarvam errors log only the status code |
| Secrets committed by mistake | `.env` ignored, `.env.example` has no values, gitleaks runs in CI |
| Vulnerable dependencies | `pip-audit` in CI, Dependabot weekly |

Not covered: there is no login, so anyone who can reach a deployed Streamlit app can use its
API keys. Run it locally or behind your own authentication.

## Known advisories with no fixed release yet

`pip-audit` (run on 2026-12-16) reports these for the current dependency tree. None has a
fixed version on PyPI yet, so CI ignores them by ID; each ignore should be removed as soon as a
fix ships.

| Package | IDs | Why it is ignored for now |
|---|---|---|
| chromadb 1.5.9 | PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815 | All four are in Chroma's HTTP server (its REST endpoints and auth provider). XORO uses Chroma in-process and never starts the server, so the vulnerable code is not reachable |
| orjson 3.13.0 (pulled in by chromadb and langsmith) | PYSEC-2026-4403, 4404, 4405, 4406 | Memory safety bugs in `dumps` and `loads`. XORO doesn't call orjson itself, but its dependencies may serialize transcript text with it, so this is an accepted risk until a fix ships, not a non-issue |
