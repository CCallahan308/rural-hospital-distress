# Publishing this repo (one-time setup)

Commands assume Windows PowerShell from the project root. macOS/Linux notes are
inline where they differ. This whole flow takes about 10 minutes.

## 0. Pre-flight (30 seconds)

```powershell
python -m pytest -q          # should be all green (scoring tests may skip)
git --version                # confirm git is installed
```

The `.gitignore` already excludes data, models, scratch work, and the internal
review docs (CAPSTONE_REVIEW.md, FIX_PROMPT.md, FIXES_APPLIED.md,
FINAL_CLEANUP.md), so they stay on your machine and do not get published.

## 1. Initialize and make the first commit

```powershell
git init -b main
git add .
git status                   # sanity check: no data/, models/, or .joblib files listed
git commit -m "Rural hospital closure-risk prediction: leakage-safe temporal-validation pipeline"
```

If `git status` shows anything large or private, stop and add it to `.gitignore`
before committing.

## 2. Create the GitHub repo and push

**Option A, GitHub CLI (easiest):**
```powershell
gh repo create rural-hospital-distress --public --source=. --remote=origin --push
```

**Option B, web UI:** create an empty public repo named `rural-hospital-distress`
(no README/license, you already have them), then:
```powershell
git remote add origin https://github.com/USERNAME/rural-hospital-distress.git
git push -u origin main
```

Replace `USERNAME` with your GitHub handle.

## 3. Wire up the badge and demo link

In `README.md`, replace every `USERNAME` with your handle. There are two places:
the CI badge at the top and the live-demo URL. Quick PowerShell replace:

```powershell
(Get-Content README.md) -replace 'USERNAME','your-handle' | Set-Content README.md
git commit -am "Set GitHub handle in README badge and demo link"
git push
```

## 4. Turn on the live demo (GitHub Pages)

The interactive dashboard is staged at `docs/index.html`.

1. On GitHub: **Settings -> Pages**.
2. **Source:** Deploy from a branch. **Branch:** `main`, **folder:** `/docs`. Save.
3. Wait about a minute. Your demo is live at
   `https://USERNAME.github.io/rural-hospital-distress/`.
4. Confirm the README demo link points there.

If you later re-run the pipeline and want to refresh the demo:
```powershell
python -m src.scoring.dashboard
Copy-Item reports\scoring_dashboard.html docs\index.html   # macOS/Linux: cp reports/scoring_dashboard.html docs/index.html
git commit -am "Refresh dashboard" ; git push
```

## 5. Confirm CI is green

Open the **Actions** tab. The `CI` workflow runs on every push: it installs the
lightweight test dependencies, lints, and runs the test suite (the scoring and quality-modeling tests
skip in CI because xgboost and the trained model bundles are not installed there). Once it passes, the
README badge turns green automatically.

## 6. Make the repo look hired-for (5 minutes)

- **About box** (top right of the repo): set the description to
  *"Leakage-safe, temporally-validated ML predicting rural hospital closure risk
  from public CMS data. An honest study of where the signal holds and breaks."*
  and add the Pages URL as the website.
- **Topics:** `machine-learning`, `healthcare`, `temporal-validation`,
  `imbalanced-classification`, `xgboost`, `shap`, `calibration`, `python`.
- **Pin the repo** on your GitHub profile (Customize your pins).
- Link the repo and the live demo from your resume and LinkedIn. Point recruiters
  at `WRITEUP.md` first; it is the story, the README is the map.

## Optional polish

- Add a short screen capture (GIF) of the dashboard near the top of the README.
  A clickable demo plus a moving image is the strongest first impression.
- Squash to a clean single initial commit if you prefer not to show the local
  iteration history.
