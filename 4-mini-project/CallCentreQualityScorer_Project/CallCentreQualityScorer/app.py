import os
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Call Centre Transcript Quality Scorer",
    page_icon="📞",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

REQUIRED_COLUMNS = [
    "call_id",
    "agent_id",
    "call_date",
    "duration_sec",
    "transcript",
    "resolved",
]
CHECKLIST_ITEMS = ["greeting", "verification", "empathy", "resolution", "closing"]

st.title("📞 Call Centre Transcript Quality Scorer")
st.caption("Upload call transcripts, review AI-generated quality evidence, and coach agents.")

# -------------------- API configuration --------------------
def get_api_key():
    """Read the Groq key from Streamlit Secrets or the local .env file."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""
    return secret_key or os.getenv("GROQ_API_KEY", "")


def get_model_name():
    try:
        secret_model = st.secrets.get("GROQ_MODEL", "")
    except Exception:
        secret_model = ""
    return secret_model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


# -------------------- Data handling --------------------
def validate_dataframe(df: pd.DataFrame):
    """Return a list of validation errors. Do not send data to AI here."""
    errors = []
    if df is None or df.empty:
        return ["The uploaded CSV is empty. Add at least one call record."]
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
        return errors

    if df["call_id"].isna().any():
        errors.append("The call_id column contains empty values.")
    if df["transcript"].isna().any():
        errors.append("The transcript column contains empty values.")
    if (df["transcript"].fillna("").astype(str).str.strip() == "").any():
        errors.append("At least one transcript is blank.")

    numeric_duration = pd.to_numeric(df["duration_sec"], errors="coerce")
    if numeric_duration.isna().any() or (numeric_duration < 0).any():
        errors.append("duration_sec must contain non-negative numbers.")

    resolved_values = df["resolved"].astype(str).str.strip().str.lower()
    invalid_resolved = ~resolved_values.isin(["yes", "no"])
    if invalid_resolved.any():
        errors.append("resolved must contain only Yes or No.")

    return errors


def prepare_dataframe(df: pd.DataFrame):
    """Normalize types after validation."""
    data = df.copy()
    data["call_id"] = data["call_id"].astype(str)
    data["agent_id"] = data["agent_id"].astype(str)
    data["call_date"] = data["call_date"].astype(str)
    data["duration_sec"] = pd.to_numeric(data["duration_sec"])
    data["transcript"] = data["transcript"].astype(str)
    data["resolved"] = data["resolved"].astype(str).str.strip().str.title()
    return data


def mask_pii(text: str) -> str:
    """Mask common phone numbers, long card-like numbers and email addresses."""
    text = str(text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[EMAIL MASKED]", text)
    text = re.sub(r"\b(?:\+?\d[\d\s().-]{8,}\d)\b", "[PHONE/NUMBER MASKED]", text)
    # Mask long digit sequences that may be card/account numbers.
    text = re.sub(r"\b\d{12,19}\b", "[CARD/ACCOUNT NUMBER MASKED]", text)
    return text


def load_prompt(filename: str, fallback: str) -> str:
    path = BASE_DIR / "prompts" / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


# -------------------- AI analysis --------------------
def analyse_call(transcript: str, resolved: str, api_key: str, model: str):
    """Send only one masked transcript and its resolution status to Groq."""
    client = Groq(api_key=api_key)
    safe_transcript = mask_pii(transcript)

    system_prompt = load_prompt(
        "scoring_prompt.txt",
        "You are a careful call-centre quality evaluator. Return only valid JSON.",
    )
    summary_prompt = load_prompt(
        "summary_prompt.txt",
        "Summarise the issue, action and outcome in three concise bullet points.",
    )
    coaching_prompt = load_prompt(
        "coaching_prompt.txt",
        "Give one specific, respectful coaching tip based on the call.",
    )

    user_prompt = f"""
Analyse this ONE customer call transcript.

CALL RESOLUTION STATUS FROM DATASET: {resolved}

TRANSCRIPT:
{safe_transcript}

{summary_prompt}

{coaching_prompt}

Return exactly one JSON object with this structure:
{{
  "summary": {{
    "issue": "one concise sentence",
    "action": "one concise sentence",
    "outcome": "one concise sentence"
  }},
  "checklist": {{
    "greeting": {{"score": "Yes or No", "quote": "exact transcript quote or empty string"}},
    "verification": {{"score": "Yes or No", "quote": "exact transcript quote or empty string"}},
    "empathy": {{"score": "Yes or No", "quote": "exact transcript quote or empty string"}},
    "resolution": {{"score": "Yes or No", "quote": "exact transcript quote or empty string"}},
    "closing": {{"score": "Yes or No", "quote": "exact transcript quote or empty string"}}
  }},
  "coaching_tip": "one practical sentence"
}}

Important:
- Every Yes must include an exact, continuous quote copied from the transcript.
- Do not invent quotes or infer that something happened without evidence.
- If there is no clear evidence, use score No and quote an empty string.
- Use only the five checklist criteria shown.
- Return JSON only, without Markdown fences.
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    raw_content = response.choices[0].message.content
    result = json.loads(raw_content)

    # Validate and normalize the AI response. Quotes must exist in original text.
    summary = result.get("summary", {})
    checklist = result.get("checklist", {})
    validated_checklist = {}

    for item in CHECKLIST_ITEMS:
        entry = checklist.get(item, {})
        proposed_score = str(entry.get("score", "No")).strip().title()
        quote = str(entry.get("quote", "") or "").strip()

        # Evidence must be an exact substring of the original transcript.
        quote_is_valid = bool(quote) and quote in transcript
        final_score = "Yes" if proposed_score == "Yes" and quote_is_valid else "No"

        validated_checklist[item] = {
            "score": final_score,
            "quote": quote if quote_is_valid else "",
            "evidence_valid": quote_is_valid,
        }

    yes_count = sum(
        1 for item in CHECKLIST_ITEMS
        if validated_checklist[item]["score"] == "Yes"
    )
    quality_score = round((yes_count / len(CHECKLIST_ITEMS)) * 100)

    return {
        "summary": {
            "issue": str(summary.get("issue", "Not provided")),
            "action": str(summary.get("action", "Not provided")),
            "outcome": str(summary.get("outcome", "Not provided")),
        },
        "checklist": validated_checklist,
        "yes_count": yes_count,
        "quality_score": quality_score,
        "coaching_tip": str(result.get("coaching_tip", "Review the call and provide specific feedback.")),
    }


# -------------------- Sidebar and dataset upload --------------------
with st.sidebar:
    st.header("Settings")
    st.write("Upload a CSV containing the required call columns.")
    uploaded_file = st.file_uploader("Upload call_transcripts.csv", type=["csv"])
    st.divider()
    st.caption("Privacy reminder: use synthetic or approved data only. Common PII is masked before AI analysis.")
    st.caption("Scores are for coaching support, not disciplinary decisions.")

sample_path = BASE_DIR / "data" / "call_transcripts.csv"

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")
        st.stop()
elif sample_path.exists():
    raw_df = pd.read_csv(sample_path)
    st.info("Showing the included synthetic sample dataset. Upload your own CSV from the sidebar to replace it.")
else:
    st.warning("No CSV found. Upload a CSV file from the sidebar.")
    st.stop()

errors = validate_dataframe(raw_df)
if errors:
    for error in errors:
        st.error(error)
    st.stop()

df = prepare_dataframe(raw_df)

# -------------------- Overview --------------------
st.subheader("Dataset preview")
st.dataframe(df.head(10), use_container_width=True, hide_index=True)
st.caption(f"Loaded {len(df)} call records.")

# All metrics below are calculated with Pandas, not the LLM.
agent_stats = (
    df.assign(resolved_numeric=df["resolved"].str.lower().eq("yes").astype(int))
      .groupby("agent_id", as_index=False)
      .agg(
          total_calls=("call_id", "count"),
          average_duration_sec=("duration_sec", "mean"),
          resolution_rate=("resolved_numeric", "mean"),
      )
)
agent_stats["average_duration_sec"] = agent_stats["average_duration_sec"].round(1)
agent_stats["resolution_rate_pct"] = (agent_stats["resolution_rate"] * 100).round(1)
agent_stats = agent_stats.drop(columns=["resolution_rate"])

total_calls = len(df)
avg_duration = df["duration_sec"].mean()
resolution_rate = df["resolved"].str.lower().eq("yes").mean() * 100

st.subheader("Call centre overview")
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total calls", f"{total_calls}")
metric2.metric("Average duration", f"{avg_duration:.1f} sec")
metric3.metric("Resolution rate", f"{resolution_rate:.1f}%")

st.subheader("Agent-level dashboard")
st.dataframe(agent_stats, use_container_width=True, hide_index=True)

# -------------------- Call selection and AI analysis --------------------
st.subheader("Individual call analysis")
call_options = df["call_id"].astype(str).tolist()
selected_call_id = st.selectbox("Choose a call ID", call_options)
selected_row = df.loc[df["call_id"] == selected_call_id].iloc[0]

left, right = st.columns(2)
with left:
    st.write(f"**Agent:** {selected_row['agent_id']}")
    st.write(f"**Call date:** {selected_row['call_date']}")
with right:
    st.write(f"**Duration:** {selected_row['duration_sec']} seconds")
    st.write(f"**Resolved in dataset:** {selected_row['resolved']}")

with st.expander("View original transcript"):
    st.text(selected_row["transcript"])

api_key = get_api_key()
model_name = get_model_name()

if not api_key:
    st.warning("Groq API key not found. Add GROQ_API_KEY to your local .env file or deployed Streamlit Secrets.")
else:
    if st.button("Analyse selected call with AI", type="primary"):
        try:
            with st.spinner("Analysing this call with Groq..."):
                analysis = analyse_call(
                    transcript=selected_row["transcript"],
                    resolved=selected_row["resolved"],
                    api_key=api_key,
                    model=model_name,
                )
            st.session_state["analysis_" + selected_call_id] = analysis
            st.session_state["analysis_model"] = model_name
        except json.JSONDecodeError:
            st.error("The AI returned invalid JSON. Please try again.")
        except Exception as exc:
            st.error(f"AI analysis failed: {exc}")
            st.info("Check your API key, model name, internet connection and Groq API access.")

analysis_key = "analysis_" + selected_call_id
if analysis_key in st.session_state:
    analysis = st.session_state[analysis_key]
    st.divider()
    st.subheader("AI analysis results")
    st.caption(f"Model: {st.session_state.get('analysis_model', model_name)}")

    a, b = st.columns(2)
    a.metric("Quality score", f"{analysis['quality_score']}%")
    b.metric("Checklist passed", f"{analysis['yes_count']} / 5")

    st.markdown("#### Call summary")
    st.write(f"**Issue:** {analysis['summary']['issue']}")
    st.write(f"**Action:** {analysis['summary']['action']}")
    st.write(f"**Outcome:** {analysis['summary']['outcome']}")

    st.markdown("#### Quality checklist and evidence")
    for item in CHECKLIST_ITEMS:
        entry = analysis["checklist"][item]
        status = "✅ Yes" if entry["score"] == "Yes" else "❌ No"
        with st.expander(f"{item.title()}: {status}"):
            if entry["quote"]:
                st.write(f'**Verified quote:** “{entry["quote"]}”')
            else:
                st.write("No valid exact quote was found in the transcript. Score set to No.")

    st.markdown("#### Coaching tip")
    st.info(analysis["coaching_tip"])

st.caption("Reminder: AI outputs can be imperfect. A human reviewer should verify important decisions.")
