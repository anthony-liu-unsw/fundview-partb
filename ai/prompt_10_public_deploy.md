# Prompt log 10 — Public deployment on Streamlit Community Cloud

## What I wanted
Get the app live on share.streamlit.io from a public GitHub repo, so the
Streamlit App & Implementation criterion is fully met before hand-in.

## Prompt(s)
- "Can you upload the app now on https://share.streamlit.io and make it private
  for now so I can see how it is working"
- "actually, can you just help me to public deploy now, the assignment is due in
  3 days"

## What the assistant produced
- A dedicated public repo `anthony-liu-unsw/fundview-partb` (branch `main`,
  entrypoint `streamlit_app.py`) containing the app, `.streamlit/` theme, and
  the precomputed `results/` CSVs, plus `requirements.txt`.
- I connected the repo on share.streamlit.io and the app deployed successfully.
- Live URL: https://fundview-partb-dsepufudxbs7vxaienwhkk.streamlit.app/

## What was wrong or risky
- Streamlit Community Cloud has no upload API and no private option: the app
  can only deploy from a public GitHub repo, so "private for now" was not
  possible.
- The clean URL `fundview-partb.streamlit.app` did not open in an incognito
  window; only the deployment-specific URL above opened anonymously. A
  logged-out (incognito) visitor is exactly how the marker will test it.
- Non-browser checks (curl) always redirect through Streamlit's session/login
  handshake even for public apps, so automated HTTP checks are NOT a reliable
  signal of privacy - only a real browser test counts.

## What I changed and why
- Deployed from a new public repo under my own GitHub account rather than the
  shared course repo, which I do not own.
- Kept `fins2026/z5364313_projectB/` as the source of truth and the public repo
  as a synced copy for deployment.
- I will submit the shareable URL (which works logged-out) together with the
  GitHub repo link, branch, and entrypoint in the submission.
