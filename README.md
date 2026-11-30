# Libas Lahore — Customer Message Triage System

A human-in-the-loop machine learning web app to classify incoming WhatsApp and Instagram DMs for **Libas Lahore** into five categories:
- **Order**
- **Price / availability question**
- **Delivery status**
- **Complaint**
- **Spam**

## Live Deployment
- **Backend API (Render):** https://libas-lahore-triage.onrender.com
- **Health Check:** https://libas-lahore-triage.onrender.com/health

## Architecture & Safeguards
- **ML Pipeline (`backend/ml.py`):** Character n-gram (`char_wb`, 2-5) TF-IDF + class-balanced Logistic Regression trained on Roman Urdu, English, and Urdu-script messages.
- **Database (`backend/db.py`):** Neon PostgreSQL stores predictions, staff corrections, and serialized model binaries (`BYTEA`) with version history.
- **Catastrophic Forgetting Protection:**
  1. **30% Correction Cap:** Staff fixes are capped at 30% of the training mix alongside the locked `seed_train.csv` baseline (`>=70%`).
  2. **Forgetting Gate (`0.05` F1 Threshold):** Every candidate model is evaluated on `fixed_test.csv` before promotion. If Macro-F1 drops or any single class F1 drops by more than `0.05`, the update is rejected automatically.
  3. **One-Click Rollback:** Archived model versions remain in PostgreSQL and can be restored anytime via `/rollback/{version_name}`.
