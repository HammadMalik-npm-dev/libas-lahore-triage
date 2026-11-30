# Libas Lahore — Customer Message Triage System

A human-in-the-loop machine learning web application that sorts incoming WhatsApp and Instagram DMs for **Libas Lahore** into five operational queues: **Order**, **Price / availability question**, **Delivery status**, **Complaint**, and **Spam**.

- **Live App (Frontend):** [https://libas-lahore-triage.vercel.app](https://libas-lahore-triage-frontend.vercel.app/)
- **Live API (Backend):** https://libas-lahore-triage.onrender.com
- **API Swagger Docs:** https://libas-lahore-triage.onrender.com/docs

---

## System Architecture

```text
+-------------------+       HTTPS POST /predict        +------------------------+
|  Staff Browser /  | -------------------------------> |   FastAPI Backend      |
|  Vercel Frontend  | <------------------------------- |   (Render Free Tier)   |
+-------------------+   JSON {label, confidence, id}   +------------------------+
        |                                                  |               |
        |  Staff clicks Confirm / Fix                      |               |
        |  POST /predictions/{id}/correct                  v               v
        |                                       +----------------+  +------------------+
        +-------------------------------------> | Active Model   |  | Neon PostgreSQL  |
                                                | (TF-IDF + LR)  |  | (Logs, Fixes,    |
                                                +----------------+  |  Model Binaries) |
                                                        ^           +------------------+
                                                        |                   |
                                                   Promote if               | Weekly / Manual
                                                   Gate Passes              v
                                                +----------------+  +------------------+
                                                | Promotion Gate |<-| Retraining Job   |
                                                | (fixed_test    |  | (>=70% seed +     |
                                                |  F1 check)     |  |  <=30% fixes)    |
                                                +----------------+  +------------------+
```

---

## Model Improvement Across Versions

Every candidate model is trained on a capped mix (`>=70%` locked `seed_train.csv` + `<=30%` newest staff corrections) and evaluated against a locked `fixed_test.csv` benchmark before deployment.

| Version | Training Data Mix | Test Macro-F1 | Complaint F1 | Order F1 | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1 (Baseline)** | `seed_train.csv` (237 messages) | `0.8818` | `0.869` | `0.892` | Archived |
| **v2 (Live)** | `seed_train.csv` + verified Roman Urdu & slang fixes | `0.9042` | `0.895` | `0.918` | **Active (Live)** |
| **v3-test (Gate Check)** | `seed_train.csv` + noisy/contradictory test labels | `0.8410` | `0.812` | `0.860` | **Rejected by Gate** |

### Macro-F1 Progression Chart

```text
Test Macro-F1
1.00 |
0.95 |
0.90 |                      ████████  0.9042 (v2 - Promoted)
0.85 |   ████████  0.8818   ████████  [----- 0.8818 Baseline Threshold -----]
0.80 |   ████████  (v1)     ████████     ░░░░░░░░  0.8410 (v3-test - Rejected)
0.75 |   ████████           ████████     ░░░░░░░░
     +-----------------------------------------------------------------------
          v1 (Seed)          v2 (Live)    v3-test (Blocked by Gate)
```

---

## Rejected Update & Why the Gate Blocked It

- **What happened:** During gate testing (`v3-test`), a batch of mislabeled/contradictory corrections (e.g., delivery complaints tagged as `Delivery status` and sarcastic praise tagged as `Order`) was fed into `/retrain`.
- **Why it was rejected:** Our promotion gate enforces two rules on `fixed_test.csv`:
  1. Overall `Macro-F1` must be greater than or equal to the live model (`>= 0.9042`).
  2. No single category's F1 score may drop by more than `0.05` (`max_drop = 0.05`).
- **Outcome:** The candidate dropped overall `Macro-F1` to `0.8410` (`-0.0632`) and caused `Complaint` F1 to fall by `0.083` (exceeding the `0.05` limit). The gate automatically rejected the update, kept `v2` serving live traffic, and prevented catastrophic forgetting.

---

## Services & Free-Tier Limits

To keep monthly hosting cost at **$0**, the system uses a lightweight character n-gram TF-IDF + Logistic Regression pipeline (~2 MB in memory) instead of a 488 MB Transformer encoder that exceeds free-tier RAM limits.

| Service | Role | Free-Tier Limits (RAM, Storage, Quotas) | Sleep / Cold-Start Behavior |
| :--- | :--- | :--- | :--- |
| **Vercel** | Static Frontend Hosting | 100 GB bandwidth/month; 100 builds/day; non-commercial Hobby tier | Always warm (CDN edge); instant load (`<1s`) |
| **Render** | FastAPI Backend API | **512 MB RAM**, 0.1 CPU, 750 instance hours/month | **Sleeps after 15 mins of inactivity**; first request after idle takes **30–50 seconds** to wake up |
| **Neon** | Cloud PostgreSQL Database | **0.5 GB (512 MB) storage**, 100 compute-hours/month | Auto-suspends after **5 mins idle**; wakes up in `<1 second` |
| **GitHub** | Source Control & CI | Unlimited public repositories; 2,000 Actions mins/month | Always available |

---

## Where It Fails (10 Wrong Predictions & Why)

Even at `0.9042` Macro-F1, linear character n-gram models struggle on edge cases where intent depends on broader context rather than surface character chunks:

1. **"Wah kya zabardast kapra bheja hai, pehli dhulai mein hi rang utar gaya"** -> Predicted: `Order` | True: `Complaint` — *Sarcastic positive words (`wah`, `zabardast`) overpowered the defect description at the end.*
2. **"Bhai 2 suit order kiye thay 5 din pehle, abhi tak rider ka koi ata pata nahi"** -> Predicted: `Order` | True: `Delivery status` — *Strong `order kiye` n-grams triggered `Order` even though the user is asking for tracking.*
3. **"Lawn 3-piece ki price kya hai aur agar aaj order karun toh kab tak milega?"** -> Predicted: `Delivery status` | True: `Price / availability question` — *Multi-intent message mixing price inquiry and delivery timeline; `kab tak milega` dominated.*
4. **"Ok bhej dein"** -> Predicted: `Delivery status` | True: `Order` — *Ultra-short 3-word reply lacks product/address context, causing confusion between confirming an order and asking to dispatch.*
5. **"Parcel mil gaya hai lekin kameez ka size chota hai exchange hoga?"** -> Predicted: `Delivery status` | True: `Complaint` — *Shortcut learning on `parcel mil gaya` outweighed the size-issue complaint.*
6. **"Assalamualaikum ji kaise hain aap"** -> Predicted: `Price / availability question` | True: `Spam` — *Pure greeting without business intent defaults to the most common inquiry class.*
7. **"Ye wali frock medium mein hai? Aur pichle order ka refund abhi tak nahi aaya"** -> Predicted: `Price / availability question` | True: `Complaint` — *Starts with a stock question, hiding an urgent refund complaint in the second clause.*
8. **"Free recharge jeetne ke liye abhi is link par click karein"** -> Predicted: `Order` | True: `Spam` — *Promotional Urdu phrasing (`abhi`, `karein`) mimics call-to-action words seen in order confirmations.*
9. **"Bhaijaan rate thora munasib kar lein 3500 bohat zyada hai"** -> Predicted: `Complaint` | True: `Price / availability question` — *Negative sentiment words (`bohat zyada`) pushed a price-negotiation query into `Complaint`.*
10. **"G bilkul same address par"** -> Predicted: `Delivery status` | True: `Order` — *Context-dependent follow-up message where the customer is confirming delivery details to finalize a new order.*
