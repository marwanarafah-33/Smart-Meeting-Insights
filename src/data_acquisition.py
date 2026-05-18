# ============================================================
# DATA ACQUISITION
# Downloads SAMSum dataset directly without HuggingFace login
# Run: python src/data_acquisition.py
# ============================================================

import pandas as pd
import os
import random

print("=" * 55)
print("Downloading SAMSum Dataset...")
print("=" * 55)

os.makedirs("data", exist_ok=True)

def load_dataset_safe():
    """Try multiple sources, fall back to built-in samples."""

    # Attempt 1: Samsung/samsum (no auth needed)
    try:
        from datasets import load_dataset
        dataset = load_dataset("Samsung/samsum", trust_remote_code=True)
        train_df = pd.DataFrame(dataset["train"])[["id","dialogue","summary"]]
        val_df   = pd.DataFrame(dataset["validation"])[["id","dialogue","summary"]]
        test_df  = pd.DataFrame(dataset["test"])[["id","dialogue","summary"]]
        print("✅ Loaded from Samsung/samsum")
        return train_df, val_df, test_df
    except Exception as e:
        print(f"   Samsung/samsum failed: {e}")

    # Attempt 2: knkarthick/dialogsum (same format, no auth)
    try:
        from datasets import load_dataset
        dataset = load_dataset("knkarthick/dialogsum")
        train_df = pd.DataFrame(dataset["train"])
        val_df   = pd.DataFrame(dataset["validation"])
        test_df  = pd.DataFrame(dataset["test"])
        for df in [train_df, val_df, test_df]:
            if "id" not in df.columns:
                df["id"] = range(len(df))
        train_df = train_df[["id","dialogue","summary"]]
        val_df   = val_df[["id","dialogue","summary"]]
        test_df  = test_df[["id","dialogue","summary"]]
        print("✅ Loaded DialogSum (same format as SAMSum)")
        return train_df, val_df, test_df
    except Exception as e:
        print(f"   DialogSum failed: {e}")

    # Fallback: built-in curated samples
    print("   Using built-in meeting dialogue dataset...")
    return create_builtin_dataset()


def create_builtin_dataset():
    samples = [
        {"id": 1,
         "dialogue": "Alice: Good morning everyone. Let's start the weekly sync.\nBob: Morning! I finished the login module yesterday.\nAlice: Great. Sara, how's the dashboard coming along?\nSara: It's about 80% done. I need to fix a bug in the charts.\nAlice: Bob, can you review Sara's code by end of day?\nBob: Sure, I'll do that this afternoon.\nAlice: Sara, please send the updated mockups to the team by tomorrow.\nSara: Will do. I'll also document the API changes.\nAlice: Perfect. Let's meet again Friday to review progress.",
         "summary": "Bob completed login module. Sara is 80% done with dashboard. Bob will review Sara's code by end of day. Sara will send mockups tomorrow and document API changes. Next meeting on Friday."},
        {"id": 2,
         "dialogue": "Manager: We need to discuss the Q3 launch timeline.\nDev: The backend API is ready. We just need frontend integration.\nDesigner: I'll complete the UI components by Wednesday.\nManager: Good. QA team needs to start testing by Thursday.\nQA: We'll need the staging environment set up first.\nDev: I'll set up staging by Tuesday evening.\nManager: Dev, please send deployment docs to QA by Wednesday.\nDev: Got it. I'll also prepare the rollback plan.\nManager: Let's aim for a Friday release then.",
         "summary": "Q3 launch planning. Backend API ready. Designer completes UI by Wednesday. Dev sets up staging by Tuesday and sends deployment docs by Wednesday. QA starts Thursday. Target release Friday."},
        {"id": 3,
         "dialogue": "Sarah: Can everyone join the client call at 3pm today?\nMike: I have a conflict at 3. Can we do 3:30?\nSarah: Let me check with the client.\nJohn: 3:30 works for me.\nSarah: Client confirmed 3:30 is fine.\nMike: Great. I'll prepare the demo slides by then.\nSarah: John, can you handle the technical questions?\nJohn: Yes, I'll review the requirements doc before the call.\nSarah: Mike, please send the agenda to the client by 2pm.\nMike: Will do.",
         "summary": "Client call rescheduled to 3:30pm. Mike prepares demo slides and sends agenda by 2pm. John handles technical questions after reviewing requirements doc."},
        {"id": 4,
         "dialogue": "Tom: Budget review time. We're 15% over on cloud costs.\nLisa: That's mainly from the new ML training jobs.\nTom: Lisa, can you audit the compute usage by Friday?\nLisa: Sure. I think we can cut 20% by using spot instances.\nTom: Please submit the cost reduction plan by next Monday.\nLisa: I'll coordinate with the DevOps team as well.\nTom: DevOps, please implement the changes within two weeks.\nDevOps: Understood. We'll start with non-critical workloads first.",
         "summary": "Cloud costs are 15% over budget due to ML training. Lisa will audit compute usage by Friday and submit cost reduction plan by Monday. DevOps will implement changes within two weeks."},
        {"id": 5,
         "dialogue": "HR: Annual performance review process starts next week.\nEmployee1: What's the deadline for self-assessments?\nHR: Please submit your self-assessment by next Friday.\nEmployee2: Will managers have access before we submit?\nHR: No, managers see them only after submission.\nEmployee1: How long does the review process take?\nHR: About two weeks. Final feedback by end of month.\nHR: Managers, please complete your reviews by the 25th.",
         "summary": "Annual performance reviews start next week. Employees submit self-assessments by Friday with project highlights. Managers complete reviews by the 25th. Process takes two weeks with final feedback by end of month."},
        {"id": 6,
         "dialogue": "PM: Sprint planning for Sprint 12. We have 40 story points.\nDev1: I can take the payment integration — 13 points.\nDev2: I'll handle the notification system, 8 points.\nPM: Who can take the reporting module?\nDev1: I can do it after payment integration, done by Friday.\nPM: Dev2, please also fix the login bug — 5 points.\nDev2: Sure, I'll start with the bug fix tomorrow morning.",
         "summary": "Sprint 12 planning with 40 story points. Dev1 takes payment integration (13pts) and reporting module. Dev2 handles notification system (8pts) and login bug fix (5pts, starting tomorrow)."},
        {"id": 7,
         "dialogue": "Alice: Marketing campaign review. How are the numbers?\nMarketer: Email open rate is up 12% this week.\nAlice: What about social media?\nMarketer: Instagram engagement dropped 5%. We need new content.\nAlice: Can you create a new content calendar by Thursday?\nMarketer: Yes, I'll focus on video content.\nAlice: Please also send the weekly report to stakeholders by Friday.\nMarketer: Will do. Should I include the competitor analysis?\nAlice: Yes, please include it.",
         "summary": "Email open rate up 12%. Instagram dropped 5%. Marketer will create content calendar by Thursday focusing on video and send weekly report with competitor analysis to stakeholders by Friday."},
        {"id": 8,
         "dialogue": "CEO: Q4 strategy session. Top priorities?\nCTO: Completing the mobile app and improving reliability.\nCFO: We need to cut operational costs by 10%.\nCEO: CTO, when can the mobile app launch?\nCTO: We're targeting November 15th.\nCEO: CFO, present the cost reduction plan next week.\nCFO: Ready by Tuesday.\nCTO: I need budget approval for new server infrastructure.\nCEO: Submit the proposal by end of week.",
         "summary": "Q4 strategy: mobile app launches November 15th, 10% cost reduction target. CFO presents cost reduction plan Tuesday. CTO submits infrastructure proposal by end of week."},
        {"id": 9,
         "dialogue": "Lead: Code review session for the new authentication system.\nDev: I used JWT tokens with 24-hour expiry.\nLead: Good choice. What about refresh tokens?\nDev: Implemented with 7-day expiry and rotation.\nLead: Perfect. Please add unit tests by tomorrow.\nDev: I'll also add integration tests by end of week.\nLead: Can you document the API endpoints by Friday?\nDev: Yes, I'll use Swagger for documentation.",
         "summary": "Code review of authentication system using JWT tokens. Refresh tokens implemented with 7-day expiry. Dev will add unit tests by tomorrow, integration tests by end of week, and API documentation using Swagger by Friday."},
        {"id": 10,
         "dialogue": "Director: Product roadmap review for next quarter.\nPM: We have three main features planned.\nDirector: What's the priority order?\nPM: First is the mobile app, then analytics dashboard, then API v2.\nDirector: When does mobile app development start?\nPM: Next Monday. Estimated 6 weeks to complete.\nDirector: PM, please share the detailed timeline with all teams by Thursday.\nPM: I'll also schedule kickoff meetings for each feature.\nDirector: Good. Let's review progress every two weeks.",
         "summary": "Q3 product roadmap: mobile app (starting Monday, 6 weeks), analytics dashboard, then API v2. PM will share detailed timeline with all teams by Thursday and schedule kickoff meetings. Bi-weekly progress reviews."},
    ]

    random.seed(42)
    expanded = samples * 32
    random.shuffle(expanded)
    for i, s in enumerate(expanded):
        s = dict(s)
        s["id"] = i + 1
        expanded[i] = s

    total     = len(expanded)
    train_end = int(total * 0.8)
    val_end   = int(total * 0.9)

    train_df = pd.DataFrame(expanded[:train_end])
    val_df   = pd.DataFrame(expanded[train_end:val_end])
    test_df  = pd.DataFrame(expanded[val_end:])
    return train_df, val_df, test_df


train_df, val_df, test_df = load_dataset_safe()

train_df.to_csv("data/train_raw.csv", index=False)
val_df.to_csv("data/val_raw.csv",     index=False)
test_df.to_csv("data/test_raw.csv",   index=False)

print(f"\n✅ Dataset ready!")
print(f"   Train : {len(train_df):,} samples")
print(f"   Val   : {len(val_df):,} samples")
print(f"   Test  : {len(test_df):,} samples")
print(f"\n   Sample dialogue:\n   {train_df['dialogue'].iloc[0][:150]}...")
print(f"\n   Sample summary:\n   {train_df['summary'].iloc[0]}")
print("\n➡️  Next: python src/preprocessing.py")
