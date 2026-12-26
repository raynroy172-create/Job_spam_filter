# Fake Job & Internship Posting Filter

A lightweight web app that checks whether a job or internship posting looks **High risk** or **Not high risk**. Paste the listing text or drop in a link for a quick verdict.

## How it works

The detector in `detector.py` runs a two-stage check behind the scenes:

1. **ML + Rule Checks** — A trained scikit-learn pipeline (`TfidfVectorizer` + `StandardScaler` + `LogisticRegression`) scores the posting alongside keyword and structural checks (un-negated fee or deposit demands, free recruiting webmail, urgent phrasing, withholding/bond clauses, and suspicious redirect links). When a URL is provided, `BeautifulSoup` also inspects HTML clues such as company logo images, `mailto:` links, and Google Form/shortlink/chat links.
2. **Gemini Verification** — If a `GEMINI_API_KEY` is configured, the posting and preliminary ML/rule signals are sent to Gemini (`google-genai` SDK with Pydantic structured output) for a second-stage check. If no key is set or the API call fails or times out, it automatically falls back to the ML + rule result.

The Streamlit interface (`app.py`) keeps the output simple: **`High risk`** or **`Not high risk`**, along with a session-only list of earlier checks.

## Project structure

```text
.
├── app.py                              # Streamlit web UI
├── detector.py                         # Scraping, feature extraction, ML pipeline, Gemini verifier
├── fake_job_detector_pipeline.joblib   # Trained scikit-learn pipeline
├── model.ipynb                         # Model training notebook
├── requirements.txt                    # Pinned Python dependencies
├── Dockerfile                          # Production container image (Python 3.12)
├── .dockerignore                       # Excludes datasets, notebook, caches, and .env
├── .streamlit/
│   └── config.toml                     # Light theme & headless server config
├── final_training_dataset.csv          # Training data (not copied into Docker image)
└── final_training_dataset.joblib       # Cached training data (not copied into Docker image)
```

## Run locally

**Requirements:** Python 3.11+ (required by `scikit-learn==1.8.0`).

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Gemini (optional, recommended):**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
   > Never commit `.env` to Git or share your API key publicly.

3. **Start the app:**
   ```bash
   streamlit run app.py
   ```
   Open **http://localhost:8501** in your browser.

You can also run a quick CLI check without starting the UI:
```bash
python detector.py
```

## Run with Docker

1. **Build the image:**
   ```bash
   docker build -t fake-job-filter:v2 .
   ```

2. **Run with your `.env` file:**
   ```bash
   docker run --rm -p 8501:8501 --env-file .env fake-job-filter:v2
   ```
   Open **http://localhost:8501**.

   Or pass the key inline without an `.env` file:
   ```bash
   docker run --rm -p 8501:8501 -e GEMINI_API_KEY="your_gemini_api_key_here" fake-job-filter:v2
   ```

   To run on a different port:
   ```bash
   docker run --rm -p 8080:8501 --env-file .env fake-job-filter:v2
   ```

The container runs as a non-root user (`appuser`), listens on `0.0.0.0:${PORT:-8501}`, exposes a `/_stcore/health` check, and excludes the large training files and `.env` via `.dockerignore`.

## Configuration

| Variable | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `GEMINI_API_KEY` | No | — | Enables Gemini verification above Logistic Regression. Without it, the app falls back to ML + rules. |
| `GEMINI_MODEL` | No | `gemini-3.5-flash` | Gemini model ID used for verification. |
| `PORT` | No | `8501` | Port Streamlit binds to inside Docker. |

## Deployment notes

- **Docker hosts (Cloud Run, Render, Railway, Fly.io):** Deploy directly from the `Dockerfile` and set `GEMINI_API_KEY` in the platform's environment variables / secrets manager.
- **Hugging Face Spaces (Docker):** Set `PORT=7860` (or `app_port: 7860` in the Space README) and add `GEMINI_API_KEY` as a Space secret.
- **Streamlit Community Cloud:** Point to `app.py` and add `GEMINI_API_KEY = "your_key_here"` in **Settings → Secrets**.

## Limitations & disclaimer

- Some job boards block automated scraping or render content with JavaScript. If link fetching fails, copy and paste the posting text into the **Paste the description** tab.
- This tool is meant as a quick second opinion — not a guarantee. Always verify the employer independently before sharing money or sensitive documents.
