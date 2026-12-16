# Call Centre Transcript Quality Scorer

Upload call transcripts (CSV) and get, per call, a 3-bullet summary,
a 5-item checklist score and a coaching tip, plus an agent-level dashboard.

Built with Streamlit, Pandas and the Groq API.

## Features
- PII masking (cards, phones, emails, addresses) before any AI call
- Quote-verified checklist: greeting, verification, empathy, resolution, closing
- All numbers calculated in pandas, not by the AI
- Agent quality dashboard

## Run locally
1. pip install -r requirements.txt
2. Create .streamlit/secrets.toml with: GROQ_API_KEY = "your-key"
3. python -m streamlit run app.py

## Required CSV columns
call_id, agent_id, call_date, duration_sec, transcript, resolved
