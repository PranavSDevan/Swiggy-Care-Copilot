from datetime import date
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

app = FastAPI(title="Care Copilot")
sessions = {}
guard = Lock()
Message = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Order(Payload):
    order_id: str = Field(pattern=r"^ORD[0-9]{6}$")
    customer_id: str = Field(pattern=r"^C[0-9]{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: Message
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(gt=0)
    order_value_inr: int = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(gt=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: int = Field(gt=0)
    is_high_value_order: bool


class Ticket(Payload):
    text: Message


class Chat(Payload):
    message: Message
    session_id: Message


@app.get("/health")
def health():
    return dict(status="ok", model_version="v2")


@app.post("/predict-risk")
def risk(order: Order):
    try:
        p = predict_one(order.model_dump(mode="json"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return dict(probability=p, threshold=RISK_THRESHOLD, flag=p >= RISK_THRESHOLD)


@app.post("/triage")
def triage(ticket: Ticket):
    category, confidence = classify_ticket(ticket.text)
    return dict(category=category, confidence=confidence)


@app.post("/ask")
def ask(chat: Chat):
    with guard:
        session = sessions.setdefault(chat.session_id, Memory())
        result = run_agent(chat.message, session)
    return dict(answer=result["answer"], trace=result["trace"])
