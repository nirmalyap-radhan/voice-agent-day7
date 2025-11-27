# src/agent.py
"""
Fraud Alert Voice Agent (auto-create-demo-on-miss)
- Loads a fraud case DB (backend/db/fraud_cases.json)
- On session start, asks user's first name (or any identifying text).
- If no case exists for that name/card, automatically creates a demo case and proceeds.
- Verifies with a SAFE non-sensitive question (last 4 card digits or securityIdentifier fragment).
- Reads suspicious transaction, asks "Did you make this?" (yes/no).
- Marks case confirmed_safe / confirmed_fraud / verification_failed and writes DB back.
"""
import logging
import json
import os
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
    RunContext,
    tokenize,
)

# Plugins
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")
logging.basicConfig(level=logging.INFO)

load_dotenv(".env.local")

# ---------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_DIR = os.path.join(BASE_DIR, "db")
DB_PATH = os.path.join(DB_DIR, "fraud_cases.json")


def ensure_db_dir():
    os.makedirs(DB_DIR, exist_ok=True)


def load_db():
    ensure_db_dir()
    if not os.path.exists(DB_PATH):
        # create sample DB with one demo case
        sample = [
            {
                "case_id": "CASE-0001",
                "userName": "Nirmalya",
                "securityIdentifier": "S-12345",
                "cardEnding": "4242",
                "case": "pending_review",
                "transactionAmount": "$129.99",
                "transactionName": "ACME Online",
                "transactionTime": "2025-11-01T14:23:00",
                "transactionCategory": "e-commerce",
                "transactionSource": "acme.example.com",
                "securityQuestion": "What are the last 4 digits of the card on file?",
                "outcome_note": "",
                "updated_at": None,
            }
        ]
        with open(DB_PATH, "w", encoding="utf-8") as f:
            json.dump(sample, f, indent=2)
        logger.info("Created sample fraud DB at %s", DB_PATH)

    try:
        with open(DB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, list):
                return []
            return data
    except Exception as e:
        logger.exception("Failed to load DB: %s", e)
        return []


def save_db(entries):
    ensure_db_dir()
    try:
        with open(DB_PATH, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        logger.info("Saved DB to %s", DB_PATH)
    except Exception as e:
        logger.exception("Failed to save DB: %s", e)


def find_case_by_username(name: str):
    name = (name or "").strip().lower()
    db = load_db()
    for c in db:
        if (c.get("userName") or "").strip().lower() == name:
            return c
    return None


def find_case_by_cardending(last4: str):
    last4 = (last4 or "").strip()
    db = load_db()
    for c in db:
        if (c.get("cardEnding") or "").strip() == last4:
            return c
    return None


def upsert_case(case_obj):
    db = load_db()
    case_id = case_obj.get("case_id")
    if not case_id:
        case_obj["case_id"] = f"CASE-{int(datetime.utcnow().timestamp())}"
    found = False
    for i, c in enumerate(db):
        if c.get("case_id") == case_obj["case_id"]:
            db[i] = case_obj
            found = True
            break
    if not found:
        db.append(case_obj)
    save_db(db)


# ---------------------------------------------------------------------
# Helper that takes a free-text input (name or last4) and returns a case.
# If not found, auto-creates a demo case with unique id and returns it.
# ---------------------------------------------------------------------
def get_or_create_case_from_input(text: str):
    """
    Try to match by name first, then by last4 digits. If none found,
    auto-create a demo case using 'text' as the userName if it looks like a name,
    or as cardEnding if 3-4 digits long.
    """
    text = (text or "").strip()
    if not text:
        # fallback: return the first pending case or create a demo
        db = load_db()
        if db:
            return db[0]
        # create a demo default
        return create_demo_case_sync("DemoUser")

    # attempt match by name
    case = find_case_by_username(text)
    if case:
        return case

    # attempt match by last 4 card digits
    if text.isdigit() and (3 <= len(text) <= 4):
        case = find_case_by_cardending(text)
        if case:
            return case

    # otherwise auto-create a demo case (use text as name)
    logger.info("Auto-creating demo case for input: %s", text)
    return create_demo_case_sync(text)


def create_demo_case_sync(name: str):
    """Synchronous creation helper used within this module (not a tool)."""
    now = datetime.utcnow().isoformat()
    case = {
        "case_id": f"CASE-{int(datetime.utcnow().timestamp())}",
        "userName": name,
        "securityIdentifier": f"S-{int(datetime.utcnow().timestamp())%100000}",
        "cardEnding": "1111",
        "case": "pending_review",
        "transactionAmount": "$19.99",
        "transactionName": "Mock Merchant",
        "transactionTime": now,
        "transactionCategory": "e-commerce",
        "transactionSource": "mockstore.example.com",
        "securityQuestion": "What are the last 4 digits of the card on file?",
        "outcome_note": "",
        "updated_at": None,
    }
    upsert_case(case)
    logger.info("Created demo case for %s -> %s", name, case["case_id"])
    return case


# ---------------------------------------------------------------------
# Tools exposed to LLM
# ---------------------------------------------------------------------
@function_tool
async def get_case_by_name(ctx: RunContext, name: str):
    """Return the fraud case for the given first name.
    If not found, auto-create a demo case and return it (so experience is uninterrupted).
    """
    case = find_case_by_username(name)
    if not case:
        logger.info("No case found for name '%s'. Auto-creating demo case.", name)
        case = create_demo_case_sync(name)
        return {"found": False, "auto_created": True, "message": f"No case found; created demo for '{name}'.", "case": case}
    return {"found": True, "case": case}


@function_tool
async def create_demo_case(ctx: RunContext, name: str):
    """Create & return a demo case for this name (explicit tool)."""
    case = create_demo_case_sync(name)
    return {"created": True, "case": case}


@function_tool
async def verify_security_answer(ctx: RunContext, case_id: str, answer: str):
    """Compare last-4 or fragment of securityIdentifier."""
    db = load_db()
    for c in db:
        if c.get("case_id") == case_id:
            expected = (c.get("cardEnding") or "").strip()
            secid = (c.get("securityIdentifier") or "").strip()
            if answer.strip() == expected or (secid and answer.strip() in secid):
                return {"verified": True}
            else:
                return {"verified": False}
    return {"verified": False, "error": "case_not_found"}


@function_tool
async def update_case_status(ctx: RunContext, case_id: str, status: str, note: str):
    """Update the case status and write DB back."""
    db = load_db()
    for c in db:
        if c.get("case_id") == case_id:
            c["case"] = status
            c["outcome_note"] = note
            c["updated_at"] = datetime.utcnow().isoformat()
            upsert_case(c)
            return {"ok": True, "case": c}
    return {"ok": False, "error": "case_not_found"}


@function_tool
async def get_or_create_case(ctx: RunContext, free_text: str):
    """Convenience tool: try to find a case from free text (name or last4); otherwise auto-create."""
    case = get_or_create_case_from_input(free_text)
    return {"case": case, "created": case.get("case_id") is not None}


# ---------------------------------------------------------------------
# Agent persona + entrypoint
# ---------------------------------------------------------------------
class FraudAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
You are a calm, professional, sandbox bank fraud representative (demo-only).
Flow:
- Greet user, ask for first name (or any identifier).
- Attempt to load the case. If it doesn't exist, create a demo case automatically and proceed.
- Perform safe verification using last-4 digits or a stored securityIdentifier fragment.
- If verification fails -> set case to verification_failed, tell user you cannot proceed, end call.
- If verification succeeds -> read transaction details, ask "Did you make this transaction?".
- If yes -> set case to confirmed_safe and note outcome.
- If no -> set case to confirmed_fraud, describe mock actions (card blocked, dispute raised).
- End call confirming the final action.
Never ask for full card numbers, PINs, passwords or other secrets.
""",
            tools=[get_case_by_name, create_demo_case, verify_security_answer, update_case_status, get_or_create_case],
        )


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    # Provide sentence tokenizer to Murf TTS plugin to avoid NoneType errors
    try:
        sentence_tokenizer = tokenize.basic.SentenceTokenizer(min_sentence_len=2)
    except Exception:
        sentence_tokenizer = None

    # Build AgentSession
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Conversation",
            tokenizer=sentence_tokenizer,
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    # Ensure DB exists (create sample if missing)
    _ = load_db()

    # Start session
    await session.start(
        agent=FraudAgent(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
