"""
API de routage automatique de requêtes clients bancaires (77 intentions fines).
MLDL M2 · MIA5 26.1 · Projet final · Secteur : Banque & relation client

Lancer avec :  uvicorn app:app --reload
Puis ouvrir  :  http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# ── Config ──────────────────────────────────────────────────────────────
ADAPTER_DIR = "./banking77-lora-adapter"   # a cote de app.py, tel que dezippe depuis Colab
BASE_MODEL_NAME = "distilbert-base-uncased"

# Les 77 intentions, dans l'ordre exact des labels 0 a 76 du dataset banking77.
# Non sauvegardees dans l'adaptateur LoRA (adapter_config.json ne contient que
# la config LoRA) : on les fixe ici en dur, pour ne pas dependre d'un reseau
# ou du dataset au demarrage du service.
LABEL_NAMES = [
    "activate_my_card", "age_limit", "apple_pay_or_google_pay", "atm_support",
    "automatic_top_up", "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit", "beneficiary_not_allowed",
    "cancel_transfer", "card_about_to_expire", "card_acceptance", "card_arrival",
    "card_delivery_estimate", "card_linking", "card_not_working",
    "card_payment_fee_charged", "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate", "card_swallowed", "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised", "change_pin", "compromised_card",
    "contactless_not_working", "country_support", "declined_card_payment",
    "declined_cash_withdrawal", "declined_transfer",
    "direct_debit_payment_not_recognised", "disposable_card_limits",
    "edit_personal_details", "exchange_charge", "exchange_rate", "exchange_via_app",
    "extra_charge_on_statement", "failed_transfer", "fiat_currency_support",
    "get_disposable_virtual_card", "get_physical_card", "getting_spare_card",
    "getting_virtual_card", "lost_or_stolen_card", "lost_or_stolen_phone",
    "order_physical_card", "passcode_forgotten", "pending_card_payment",
    "pending_cash_withdrawal", "pending_top_up", "pending_transfer", "pin_blocked",
    "receiving_money", "Refund_not_showing_up", "request_refund",
    "reverted_card_payment?", "supported_cards_and_currencies",
    "terminate_account", "top_up_by_bank_transfer_charge", "top_up_by_card_charge",
    "top_up_by_cash_or_cheque", "top_up_failed", "top_up_limits", "top_up_reverted",
    "topping_up_by_card", "transaction_charged_twice", "transfer_fee_charged",
    "transfer_into_account", "transfer_not_received_by_recipient",
    "transfer_timing", "unable_to_verify_identity", "verify_my_identity",
    "verify_source_of_funds", "verify_top_up", "virtual_card_not_working",
    "visa_or_mastercard", "why_verify_identity", "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]
NUM_LABELS = len(LABEL_NAMES)   # 77
MAX_LENGTH = 64
TOP_K = 3

device = "cuda" if torch.cuda.is_available() else "cpu"

# Etat partage, rempli une seule fois au demarrage (lifespan), jamais recharge
# a chaque requete — cf. J4 slide 14 : "le modele est un detail d'implementation".
ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[startup] Chargement du modele sur {device}...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME, num_labels=NUM_LABELS
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.to(device)
    model.eval()

    ml_models["tokenizer"] = tokenizer
    ml_models["model"] = model
    print("[startup] Modele pret.")

    yield   # l'app tourne ici

    ml_models.clear()
    print("[shutdown] Modele libere.")


app = FastAPI(
    title="Banking77 Intent Router",
    description="Classifie une requete client bancaire parmi 77 intentions fines (LoRA sur DistilBERT).",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas Pydantic (le contrat, pas le modele) ───────────────────────
class PredictRequest(BaseModel):
    text: str = Field(
        ..., min_length=1, max_length=1000,
        description="La requete client en anglais",
        examples=["I am still waiting on my card?"],
    )


class IntentScore(BaseModel):
    intent: str
    score: float


class PredictResponse(BaseModel):
    text: str
    top_predictions: list[IntentScore]


# ── Endpoints ───────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "Banking77 Intent Router — voir /docs"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if "model" not in ml_models:
        raise HTTPException(status_code=503, detail="Modele pas encore charge")

    tokenizer = ml_models["tokenizer"]
    model = ml_models["model"]

    inputs = tokenizer(
        payload.text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    top_probs, top_idx = torch.topk(probs, k=TOP_K)
    top_predictions = [
        IntentScore(intent=LABEL_NAMES[i], score=round(p.item(), 4))
        for p, i in zip(top_probs, top_idx)
    ]

    return PredictResponse(text=payload.text, top_predictions=top_predictions)
