# Call Centre Transcript Quality Scorer (AI-51)

A Streamlit mini-project that loads call transcripts from CSV, calculates agent-level statistics with Pandas, and uses the Groq API to produce a three-part call summary, a five-item quality checklist with transcript evidence, and one coaching tip.

## Features
- CSV upload and required-column validation
- Dataset preview
- Average call duration and resolution rate by agent using Pandas
- Per-call AI summary: issue, action, outcome
- Five checklist criteria: greeting, verification, empathy, resolution, closing
- Python exact-substring validation for every AI evidence quote
- Quality score calculated in Python (Yes count / 5 × 100)
- Common phone numbers, email addresses and long number sequences masked before AI analysis

## Dataset
`data/call_transcripts.csv` contains 40 synthetic sample records. Do not upload real customer or confidential data.

Required CSV columns:
`call_id, agent_id, call_date, duration_sec, transcript, resolved`

`resolved` must be Yes or No.

## Setup (Windows)
1. Install Python and VS Code.
2. Open this folder in VS Code.
3. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Copy `.env.example` to `.env`.
6. Add your own Groq API key to `.env`:
   ```text
   GROQ_API_KEY=your_real_key
   GROQ_MODEL=llama-3.3-70b-versatile
   ```
7. Run:
   ```bash
   streamlit run app.py
   ```

Never commit `.env` or expose your API key.

## AI workflow
1. User uploads a CSV.
2. Pandas validates the columns and computes dataset/agent statistics.
3. The user selects one call.
4. Common PII patterns are masked.
5. Only that selected transcript is sent to Groq.
6. Groq returns JSON containing summary, checklist scores/evidence and coaching tip.
7. Python checks that each Yes quote is an exact substring of the original transcript. A missing or invalid quote forces the criterion to No.
8. Python calculates the quality score.

## Prompts
The prompt text is stored in `prompts/`. The app reads the scoring, summary and coaching prompt files.

## Deployment
Deploy this repository to Streamlit Community Cloud. Add `GROQ_API_KEY` and optionally `GROQ_MODEL` in the app's Secrets settings. Do not put secrets in source code.

## Model
The default model is configured by `GROQ_MODEL` in `.env` or Streamlit Secrets. Verify that the selected model is currently available to your Groq account.

## Responsible AI
- Use synthetic or approved data only.
- Mask common PII patterns before sending transcripts to the model.
- Review AI outputs; models can make mistakes.
- Use scores for coaching support, not disciplinary decisions.

## Testing
See `test-log.md`. Run the listed cases and replace the status with your actual results before submission.
