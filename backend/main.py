import json
import joblib
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from db import get_conn, init_db, serialize_model, deserialize_model
from ml import (
    LABELS,
    V1_PATH,
    build_pipeline,
    build_training_mix,
    check_promotion_gate,
    evaluate_model,
    load_seed_df,
    load_test_df,
)

STATE = {"model": None, "version_name": "v1", "per_class_f1": {}}


def seed_initial_v1():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM model_versions WHERE status = 'active' ORDER BY id DESC LIMIT 1;")
            active = cur.fetchone()
            if active and active["model_bytes"]:
                STATE["model"] = deserialize_model(active["model_bytes"])
                STATE["version_name"] = active["version_name"]
                STATE["per_class_f1"] = active["per_class_f1"]
                return

            model_v1 = joblib.load(V1_PATH)
            test_df = load_test_df()
            seed_df = load_seed_df()
            macro, per_class = evaluate_model(model_v1, test_df)

            cur.execute(
                """
                INSERT INTO model_versions
                    (version_name, status, corrections_used, total_train_rows, macro_f1, per_class_f1, notes, model_bytes)
                VALUES (%s, 'active', 0, %s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (version_name) DO UPDATE SET status = 'active';
                """,
                (
                    "v1",
                    len(seed_df),
                    macro,
                    json.dumps(per_class),
                    "Initial baseline trained on seed_train.csv",
                    serialize_model(model_v1),
                ),
            )
        conn.commit()
        STATE["model"] = model_v1
        STATE["version_name"] = "v1"
        STATE["per_class_f1"] = per_class
    finally:
        conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    seed_initial_v1()
    yield


app = FastAPI(title="Libas Lahore Message Classifier API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class CorrectRequest(BaseModel):
    corrected_label: str


@app.get("/health")
def health():
    return {"status": "ok", "active_model": STATE["version_name"], "labels": LABELS}


@app.post("/predict")
def predict(req: PredictRequest):
    clean_text = req.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    model = STATE["model"]
    probs = model.predict_proba([clean_text])[0]
    classes = list(model.classes_)
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    best_idx = int(probs.argmax())
    pred_label = classes[best_idx]
    confidence = round(float(probs[best_idx]), 4)

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO predictions (text, predicted_label, confidence, probabilities, model_version)
                VALUES (%s, %s, %s, %s::jsonb, %s)
                RETURNING id, created_at;
                """,
                (clean_text, pred_label, confidence, json.dumps(prob_map), STATE["version_name"]),
            )
            row = cur.fetchone()
        conn.commit()
    finally:
        conn.close()

    return {
        "id": row["id"],
        "text": clean_text,
        "predicted_label": pred_label,
        "confidence": confidence,
        "needs_review": confidence < 0.65,
        "probabilities": prob_map,
        "model_version": STATE["version_name"],
        "created_at": row["created_at"].isoformat(),
    }


@app.get("/review-queue")
def review_queue(only_unreviewed: bool = True, limit: int = 50):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if only_unreviewed:
                cur.execute(
                    """
                    SELECT id, text, predicted_label, confidence, model_version, reviewed, created_at
                    FROM predictions
                    WHERE reviewed = FALSE
                    ORDER BY confidence ASC, id DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
            else:
                cur.execute(
                    """
                    SELECT id, text, predicted_label, confidence, model_version, reviewed, created_at
                    FROM predictions
                    ORDER BY id DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
            items = cur.fetchall()
            cur.execute("SELECT COUNT(*) AS cnt FROM corrections;")
            total_corr = cur.fetchone()["cnt"]
    finally:
        conn.close()

    return {"items": items, "total_corrections": total_corr, "labels": LABELS}


@app.post("/predictions/{pred_id}/correct")
def submit_correction(pred_id: int, req: CorrectRequest):
    if req.corrected_label not in LABELS:
        raise HTTPException(status_code=400, detail=f"Label must be one of {LABELS}")

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM predictions WHERE id = %s;", (pred_id,))
            pred = cur.fetchone()
            if not pred:
                raise HTTPException(status_code=404, detail="Prediction not found.")

            cur.execute("UPDATE predictions SET reviewed = TRUE WHERE id = %s;", (pred_id,))
            cur.execute("DELETE FROM corrections WHERE prediction_id = %s;", (pred_id,))

            saved_correction = False
            if req.corrected_label != pred["predicted_label"]:
                cur.execute(
                    """
                    INSERT INTO corrections (prediction_id, text, old_label, corrected_label)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (pred_id, pred["text"], pred["predicted_label"], req.corrected_label),
                )
                saved_correction = True

            cur.execute("SELECT COUNT(*) AS cnt FROM corrections;")
            total_corr = cur.fetchone()["cnt"]
        conn.commit()
    finally:
        conn.close()

    return {
        "prediction_id": pred_id,
        "saved_correction": saved_correction,
        "total_corrections": total_corr,
    }


@app.post("/retrain")
def retrain():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT text, corrected_label FROM corrections ORDER BY id ASC;")
            corr_rows = cur.fetchall()
            cur.execute("SELECT COUNT(*) AS cnt FROM model_versions;")
            next_num = cur.fetchone()["cnt"] + 1
    finally:
        conn.close()

    if len(corr_rows) == 0:
        raise HTTPException(status_code=400, detail="No staff corrections recorded yet.")

    seed_df = load_seed_df()
    test_df = load_test_df()
    mix_df, used_corr = build_training_mix(seed_df, corr_rows, max_share=0.30)

    cand_model = build_pipeline()
    cand_model.fit(mix_df["text"], mix_df["label"])
    cand_macro, cand_per_class = evaluate_model(cand_model, test_df)

    passed, drops, broken = check_promotion_gate(STATE["per_class_f1"], cand_per_class, max_drop=0.05)
    version_name = f"v{next_num}"
    corr_share = round(used_corr / len(mix_df) * 100, 1)

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if passed:
                notes = (
                    f"Promoted: Macro-F1={cand_macro:.3f}, "
                    f"corrections={used_corr}/{len(mix_df)} ({corr_share}% <= 30% cap)."
                )
                cur.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'active';")
                cur.execute(
                    """
                    INSERT INTO model_versions
                        (version_name, status, corrections_used, total_train_rows, macro_f1, per_class_f1, notes, model_bytes)
                    VALUES (%s, 'active', %s, %s, %s, %s::jsonb, %s, %s);
                    """,
                    (
                        version_name,
                        used_corr,
                        len(mix_df),
                        cand_macro,
                        json.dumps(cand_per_class),
                        notes,
                        serialize_model(cand_model),
                    ),
                )
                STATE["model"] = cand_model
                STATE["version_name"] = version_name
                STATE["per_class_f1"] = cand_per_class
            else:
                notes = f"Rejected by forgetting gate (>0.05 F1 drop in: {broken})."
                cur.execute(
                    """
                    INSERT INTO model_versions
                        (version_name, status, corrections_used, total_train_rows, macro_f1, per_class_f1, notes, model_bytes)
                    VALUES (%s, 'rejected', %s, %s, %s, %s::jsonb, %s, NULL);
                    """,
                    (
                        version_name,
                        used_corr,
                        len(mix_df),
                        cand_macro,
                        json.dumps(cand_per_class),
                        notes,
                    ),
                )
        conn.commit()
    finally:
        conn.close()

    return {
        "promoted": passed,
        "version_name": version_name,
        "active_model": STATE["version_name"],
        "macro_f1": cand_macro,
        "per_class_f1": cand_per_class,
        "per_class_drops": drops,
        "corrections_used": used_corr,
        "correction_share_pct": corr_share,
        "notes": notes,
    }


@app.get("/versions")
def list_versions():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, version_name, status, corrections_used, total_train_rows,
                       macro_f1, per_class_f1, notes, created_at
                FROM model_versions
                ORDER BY id DESC;
                """
            )
            versions = cur.fetchall()
    finally:
        conn.close()
    return {"active_model": STATE["version_name"], "versions": versions}


@app.post("/rollback/{version_name}")
def rollback(version_name: str):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM model_versions WHERE version_name = %s AND model_bytes IS NOT NULL;",
                (version_name,),
            )
            target = cur.fetchone()
            if not target:
                raise HTTPException(
                    status_code=404,
                    detail="Version not found or was rejected (no saved weights).",
                )
            cur.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'active';")
            cur.execute(
                "UPDATE model_versions SET status = 'active' WHERE version_name = %s;",
                (version_name,),
            )
        conn.commit()
    finally:
        conn.close()

    STATE["model"] = deserialize_model(target["model_bytes"])
    STATE["version_name"] = target["version_name"]
    STATE["per_class_f1"] = target["per_class_f1"]
    return {"active_model": STATE["version_name"], "macro_f1": target["macro_f1"]}
