# ============================================================
# AI DIALOGUE ANALYZER — Streamlit App
# Run: streamlit run app.py
# ============================================================

import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.summarizer import summarize
from src.action_extractor import extract_action_items

st.set_page_config(page_title="AI Dialogue Analyzer", page_icon="🗒️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px; padding: 2.5rem 3rem;
    margin-bottom: 2rem; color: white;
}
.hero h1 { font-size: 2rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
.hero p  { color: rgba(255,255,255,0.55); margin-top: 0.4rem; font-size: 0.95rem; }

.type-badge {
    display: inline-block; border-radius: 20px;
    padding: 0.25rem 0.9rem; font-size: 0.8rem;
    font-weight: 600; margin-bottom: 1rem; letter-spacing: 0.3px;
}
.summary-box {
    background: #f8fafc; border-left: 4px solid #3b82f6;
    border-radius: 8px; padding: 1rem 1.3rem;
    color: #1e293b; line-height: 1.75; font-size: 0.93rem;
    margin-bottom: 1.2rem;
}
.action-row {
    background: white; border: 1px solid #e2e8f0;
    border-left: 4px solid #22c55e; border-radius: 8px;
    padding: 0.65rem 1rem; margin: 0.35rem 0;
    color: #1e293b; font-size: 0.88rem;
}
.deadline-badge {
    background: #fef9c3; border: 1px solid #fbbf24; color: #92400e;
    border-radius: 4px; padding: 0.1rem 0.45rem;
    font-size: 0.72rem; font-weight: 600; margin-left: 0.4rem;
}
.stat-box {
    background: white; border: 1px solid #e2e8f0;
    border-radius: 10px; padding: 1rem; text-align: center; margin-bottom: 1rem;
}
.stat-num   { font-size: 1.8rem; font-weight: 700; color: #3b82f6; }
.stat-label { font-size: 0.72rem; color: #94a3b8; margin-top: 0.2rem; }
.ml-badge {
    background: #ede9fe; color: #6d28d9; border-radius: 6px;
    padding: 0.15rem 0.55rem; font-size: 0.72rem; font-weight: 700;
}
.info-box {
    background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px;
    padding: 0.8rem 1rem; font-size: 0.8rem; color: #166534; margin-top: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div style="font-size:2rem; margin-bottom:0.5rem">🗒️</div>
    <h1>AI Dialogue Analyzer</h1>
    <p>Paste any dialogue — meeting, chat, interview, support — and get an instant summary & action items</p>
</div>
""", unsafe_allow_html=True)

TYPE_CONFIG = {
    "operational": {"emoji": "📋", "label": "Meeting / Operational", "color": "#1d4ed8", "bg": "#dbeafe"},
    "casual":      {"emoji": "💬", "label": "Casual Chat",            "color": "#15803d", "bg": "#dcfce7"},
    "interview":   {"emoji": "🎯", "label": "Interview",              "color": "#7e22ce", "bg": "#f3e8ff"},
    "general":     {"emoji": "💭", "label": "General",                "color": "#374151", "bg": "#f3f4f6"},
}

SAMPLES = {
    "📋 Product Launch Meeting": """Alice: Good morning everyone. Let's get started with the product launch planning.
Bob: Sure. We need to finalize the marketing materials by Friday.
Alice: Agreed. Sara, can you please prepare the social media campaign by end of day Thursday?
Sara: Yes, I will have it ready. I also need to coordinate with the design team.
Bob: I will contact the design team today and send them the brand guidelines.
Alice: Great. John should review the final proposal and submit it by Monday morning.
John: Noted. I will also reach out to the legal team to check compliance.
Alice: Let's schedule a follow-up meeting for next Wednesday to review progress.
Bob: I will send the calendar invites to everyone by tomorrow.""",

    "🏥 Medical Team Round": """Dr. Hassan: Before we finish today, let's review the patient schedule for tomorrow morning.
Nurse Salma: We currently have twelve appointments confirmed, including three follow-up cases after surgery.
Dr. Hassan: Any emergency cases added overnight?
Nurse Salma: One possible emergency came in an hour ago with chest pain and dizziness. They are waiting for test results.
Yara: Should I prepare an extra examination room just in case?
Dr. Hassan: Yes, please. Also make sure the ECG machine is fully charged.
Yara: Already checked it this morning. Everything is working properly.
Nurse Salma: We are also running low on disposable gloves in Room 2.
Dr. Hassan: Please remind the reception desk to reduce waiting times. Patients complained again today.
Yara: I can reorganize the appointment timings to avoid overcrowding.
Dr. Hassan: Perfect. Let's prioritize that before the weekend.""",

    "💬 Casual Chat": """Maya: You're late again.
Omar: I know but this time I actually have a good excuse.
Maya: Last time your excuse was that a cat followed you home.
Omar: And it did. His name is Captain Whiskers now.
Maya: So what is today's excuse?
Omar: My cousin borrowed my headphones and connected them to the neighbor's TV.
Maya: That is actually funny.
Omar: Thank you. I suffered for this comedy.
Maya: Fair point. So coffee?
Omar: Only if you are paying. Captain Whiskers drained my budget.""",

    "🏃 Sprint Review": """Mike: Welcome to our sprint review. Let's discuss what we completed this sprint.
Emma: The authentication module is done. We need to deploy it to staging by tomorrow.
Mike: Good. David, can you review the test cases and send feedback by end of week?
David: Will do. I also need to update the documentation before the release.
Emma: I will prepare the demo for the client meeting on Friday.
Mike: We must fix the performance bug before the next sprint. James, please handle it.
James: Sure, I will have a fix ready by Tuesday.
Mike: Everyone please update your tickets by end of day.""",
}

# ── Load model info ───────────────────────────────────────────
def get_model_info():
    try:
        import joblib
        return joblib.load("models/model_info.pkl")
    except Exception:
        return None

model_info = get_model_info()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 ML Model")
    if model_info:
        st.success("✅ Model Loaded")
        st.markdown(f"**Algorithm:** {model_info['model_name']}")
        st.markdown(f"**Dataset:** {model_info.get('dataset', 'SAMSum')}")
        st.markdown(f"**Train size:** {model_info.get('train_size', 'N/A')} sentences")
        col1, col2 = st.columns(2)
        col1.metric("Accuracy",  f"{model_info['accuracy']*100:.1f}%")
        col2.metric("F1-Score",  f"{model_info['f1']*100:.1f}%")
        col1.metric("Precision", f"{model_info['precision']*100:.1f}%")
        col2.metric("Recall",    f"{model_info['recall']*100:.1f}%")
    else:
        st.warning("Model not trained yet")
        st.code("python src/model_training.py", language="bash")

    st.markdown("---")
    st.markdown("## 📋 NLP Pipeline")
    steps = [
        "Data Acquisition (SAMSum)",
        "Data Cleaning",
        "Preprocessing (NLTK)",
        "Feature Engineering",
        "Model Training (LR)",
        "Deployment (Streamlit)",
    ]
    for i, s in enumerate(steps, 1):
        st.markdown(f"{i}. ✅ {s}")

# ── Main layout ───────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 📝 Input")
    choice = st.selectbox("Load a sample:", ["— paste your own —"] + list(SAMPLES.keys()))
    default = SAMPLES.get(choice, "")
    transcript = st.text_area(
        "Paste any dialogue here:",
        value=default,
        height=340,
        placeholder="Alice: We need to finalize the report by Friday.\nBob: I will send it tomorrow morning."
    )
    btn = st.button("🔍 Analyze Dialogue", type="primary", use_container_width=True)
    st.markdown("""
    <div class="info-box">
        🧠 <strong>How it works:</strong><br>
        • <strong>Summary</strong> — Extractive NLP: scores sentences by importance<br>
        • <strong>Action Items</strong> — Trained Logistic Regression classifier<br>
        • <strong>Features</strong> — TF-IDF + Word2Vec (trained on SAMSum)
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("### 📊 Results")

    if btn:
        if not transcript or len(transcript.strip().split()) < 5:
            st.warning("⚠️ Please enter at least a few sentences.")
        else:
            with st.spinner("Generating summary..."):
                summary, dtype = summarize(transcript)
            with st.spinner("Detecting action items..."):
                extracted = extract_action_items(transcript)

            action_items = extracted["action_items"]
            names        = extracted["names"]
            deadlines    = extracted["deadlines"]
            using_ml     = extracted["using_ml"]
            cfg          = TYPE_CONFIG.get(dtype, TYPE_CONFIG["general"])

            # Type badge
            st.markdown(
                f'<div class="type-badge" style="background:{cfg["bg"]};color:{cfg["color"]}">'
                f'{cfg["emoji"]} {cfg["label"]}</div>',
                unsafe_allow_html=True
            )

            # Stats
            c1, c2, c3 = st.columns(3)
            c1.markdown(f'<div class="stat-box"><div class="stat-num">{len(transcript.split())}</div><div class="stat-label">Words</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="stat-box"><div class="stat-num">{len(action_items)}</div><div class="stat-label">Action Items</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="stat-box"><div class="stat-num">{len(names)}</div><div class="stat-label">People</div></div>', unsafe_allow_html=True)

            # Summary
            st.markdown("#### 📋 Summary")
            # Render each paragraph separately for clean display
            summary_html = "".join(
                f"<p style='margin:0 0 0.8rem 0'>{p.strip()}</p>"
                for p in summary.split("\n\n") if p.strip()
            )
            st.markdown(f'<div class="summary-box">{summary_html}</div>',
                        unsafe_allow_html=True)

            # Action items
            ml_tag = '<span class="ml-badge">🤖 ML Model</span>' if using_ml else ""
            st.markdown(f"#### ✅ Action Items ({len(action_items)}) {ml_tag}", unsafe_allow_html=True)
            if action_items:
                for item in action_items:
                    badges = "".join(
                        f'<span class="deadline-badge">⏰ {d}</span>'
                        for d in item["deadlines"]
                    )
                    st.markdown(
                        f'<div class="action-row">✅ {item["text"]} {badges}</div>',
                        unsafe_allow_html=True
                    )
            else:
                if dtype == "casual":
                    st.info("💬 Casual conversation — no action items expected.")
                else:
                    st.info("No action items detected.")

            # People & Deadlines
            if names or deadlines:
                st.markdown("#### 🎯 People & Deadlines")
                ca, cb = st.columns(2)
                with ca:
                    if names:
                        st.markdown("**👥 People mentioned:**")
                        for n in names:
                            st.markdown(f"• {n}")
                with cb:
                    if deadlines:
                        st.markdown("**📅 Deadlines detected:**")
                        for d in set(deadlines):
                            st.markdown(f"• {d}")
    else:
        st.markdown("""
        <div style="background:#f8fafc;border:2px dashed #cbd5e0;border-radius:12px;
                    padding:3rem;text-align:center;color:#94a3b8;margin-top:1rem;">
            <div style="font-size:2.5rem">🗒️</div>
            <div style="margin-top:0.8rem;font-size:0.95rem;">
                Select a sample or paste any dialogue<br>
                then click <strong>Analyze Dialogue</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#94a3b8;font-size:0.78rem;'>"
    "Logistic Regression · TF-IDF · Word2Vec · NLTK · SAMSum · Streamlit"
    "</p>",
    unsafe_allow_html=True
)
