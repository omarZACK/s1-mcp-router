"""
Stage 2: Prepare BANKING77 Dataset & MCP Tools Registry for s1-mcp-router.

Outputs:
    - data/tools_registry.json : Full MCP tool schemas (77 banking tools + metadata)
    - data/label_map.json      : Ordered label mapping (77 tools + out_of_scope = 78 choices)
    - data/train.jsonl         : Stratified training split (90% of train + OOS train)
    - data/val.jsonl           : Stratified validation split (10% of train + OOS val) for calibration
    - data/test.jsonl          : Official test split + dedicated unseen OOS test examples
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from sklearn.model_selection import train_test_split

SEED = 42
OOS_LABEL = "out_of_scope"


# ---------------------------------------------------------------------------
# 1. Dataset Loading (Parquet-first with safe fallback)
# ---------------------------------------------------------------------------
def load_banking77_splits() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load BANKING77 train and test splits returning normalized (text,
    intent) records."""
    candidates = [
        ("mteb/banking77", {}),
        ("legacy-datasets/banking77", {}),
        ("PolyAI/banking77", {"trust_remote_code": True}),
    ]

    ds = None
    used_repo = ""
    last_error: Exception | None = None

    for repo_id, kwargs in candidates:
        try:
            ds = load_dataset(repo_id, **kwargs)
            used_repo = repo_id
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc

    if ds is None:
        raise RuntimeError(
            f"Failed to load BANKING77 from Hugging Face. Last error: {last_error}"
        )

    print(f"[INFO] Loaded BANKING77 from: {used_repo}")

    def extract_split(split_name: str) -> list[dict[str, str]]:
        split = ds[split_name]
        columns = set(split.column_names)
        label_feature = split.features.get("label")
        label_names = (
            list(label_feature.names)
            if label_feature is not None and hasattr(label_feature, "names")
            else None
        )

        records: list[dict[str, str]] = []
        for row in split:
            text = str(row["text"]).strip()
            if "label_text" in columns and row["label_text"]:
                intent = str(row["label_text"]).strip()
            elif label_names is not None:
                intent = str(label_names[int(row["label"])]).strip()
            else:
                raise ValueError("Unable to resolve intent label text from dataset.")
            records.append({"text": text, "intent": intent})
        return records

    return extract_split("train"), extract_split("test")


# ---------------------------------------------------------------------------
# 2. Domain Classification & MCP Tool Schema Generation
# ---------------------------------------------------------------------------
def sanitize_identifier(raw: str) -> str:
    """Convert raw intent string into a valid snake_case MCP tool
    identifier."""
    cleaned = raw.lower().strip().replace(" ", "_").replace("-", "_")
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def infer_domain(intent: str) -> str:
    """Assign each BANKING77 intent to one of 7 banking MCP domains."""
    i = intent.lower()
    if any(k in i for k in ("atm", "cash_withdrawal", "cash_received")):
        return "cash_atm"
    if any(k in i for k in ("top_up", "topup")):
        return "top_up"
    if any(k in i for k in ("transfer", "beneficiary", "receiving_money")):
        return "transfers"
    if any(k in i for k in ("exchange", "currency", "currencies", "fiat")):
        return "exchange"
    if any(k in i for k in ("refund", "direct_debit", "extra_charge", "fee_charged")):
        return "payments"
    if any(
        k in i
        for k in ("card", "pin", "contactless", "apple_pay", "visa", "mastercard")
    ):
        return "cards"
    if any(
        k in i
        for k in (
            "identity",
            "verify",
            "passcode",
            "account",
            "personal_details",
            "age_limit",
            "country_support",
            "phone",
            "source_of_funds",
        )
    ):
        return "account"
    return "payments"


def infer_risk_profile(intent: str) -> tuple[str, bool]:
    """Return (risk_level, requires_confirmation) for Policy Guard
    integration."""
    i = intent.lower()
    high_risk_keywords = (
        "terminate_account",
        "cancel_transfer",
        "lost_or_stolen",
        "compromised_card",
        "card_payment_not_recognised",
        "cash_withdrawal_not_recognised",
        "request_refund",
    )
    medium_risk_keywords = (
        "change_pin",
        "edit_personal_details",
        "activate_my_card",
        "order_physical_card",
        "automatic_top_up",
        "direct_debit",
    )
    if any(k in i for k in high_risk_keywords):
        return "high", True
    if any(k in i for k in medium_risk_keywords):
        return "medium", False
    return "low", False


def build_input_schema(intent: str, domain: str) -> dict[str, Any]:
    """Generate a realistic JSON Schema for an MCP banking tool based on
    domain & intent."""
    i = intent.lower()
    properties: dict[str, Any] = {
        "user_query": {
            "type": "string",
            "description": "Original customer request text for audit logging.",
        }
    }
    required: list[str] = ["user_query"]

    if domain == "cards":
        properties["card_last4"] = {
            "type": "string",
            "pattern": "^[0-9]{4}$",
            "description": "Last 4 digits of the affected card, if known.",
        }
        if any(
            k in i for k in ("payment", "charge", "declined", "reverted", "pending")
        ):
            properties["transaction_id"] = {
                "type": "string",
                "description": "Identifier of the card transaction.",
            }
            properties["merchant_name"] = {
                "type": "string",
                "description": "Merchant associated with the card transaction.",
            }
            properties["amount"] = {
                "type": "number",
                "minimum": 0,
                "description": "Transaction amount.",
            }
        elif any(k in i for k in ("arrival", "delivery", "order", "physical")):
            properties["shipping_country"] = {
                "type": "string",
                "description": "ISO country code or destination country for card delivery.",
            }
            properties["order_date"] = {
                "type": "string",
                "format": "date",
                "description": "Date when the card was ordered (YYYY-MM-DD).",
            }

    elif domain == "transfers":
        properties["transfer_id"] = {
            "type": "string",
            "description": "Reference ID of the bank transfer, if available.",
        }
        properties["amount"] = {
            "type": "number",
            "minimum": 0,
            "description": "Transfer amount.",
        }
        properties["currency"] = {
            "type": "string",
            "minLength": 3,
            "maxLength": 3,
            "description": "3-letter ISO currency code (e.g., USD, EUR, GBP).",
        }
        if any(k in i for k in ("beneficiary", "cancel", "into_account")):
            properties["recipient_name"] = {
                "type": "string",
                "description": "Beneficiary or recipient name.",
            }

    elif domain == "cash_atm":
        properties["amount"] = {
            "type": "number",
            "minimum": 0,
            "description": "Withdrawal amount requested at the ATM.",
        }
        properties["currency"] = {
            "type": "string",
            "minLength": 3,
            "maxLength": 3,
            "description": "3-letter ISO currency code.",
        }
        properties["atm_location"] = {
            "type": "string",
            "description": "City or ATM operator location.",
        }

    elif domain == "top_up":
        properties["amount"] = {
            "type": "number",
            "minimum": 0,
            "description": "Top-up amount.",
        }
        properties["funding_source"] = {
            "type": "string",
            "enum": [
                "debit_card",
                "credit_card",
                "bank_transfer",
                "apple_pay",
                "google_pay",
            ],
            "description": "Payment source used for the top-up.",
        }

    elif domain == "exchange":
        properties["source_currency"] = {
            "type": "string",
            "minLength": 3,
            "maxLength": 3,
            "description": "Source 3-letter ISO currency code.",
        }
        properties["target_currency"] = {
            "type": "string",
            "minLength": 3,
            "maxLength": 3,
            "description": "Target 3-letter ISO currency code.",
        }
        properties["amount"] = {
            "type": "number",
            "minimum": 0,
            "description": "Amount to convert or inspect.",
        }

    elif domain == "payments":
        properties["transaction_id"] = {
            "type": "string",
            "description": "Payment or transaction reference ID.",
        }
        properties["amount"] = {
            "type": "number",
            "minimum": 0,
            "description": "Payment or refund amount.",
        }
        properties["reason"] = {
            "type": "string",
            "description": "Brief description of the billing or refund issue.",
        }

    elif domain == "account":
        properties["account_id"] = {
            "type": "string",
            "description": "Customer account identifier, if provided.",
        }
        if "verify" in i or "identity" in i:
            properties["document_type"] = {
                "type": "string",
                "enum": [
                    "passport",
                    "national_id",
                    "drivers_license",
                    "proof_of_address",
                ],
                "description": "Verification document type.",
            }
        elif "edit" in i:
            properties["field_to_update"] = {
                "type": "string",
                "enum": ["email", "phone", "address", "legal_name"],
                "description": "Profile field requested for modification.",
            }

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def build_tools_registry(
    intents: list[str],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """
    Create deterministic mapping from raw BANKING77 intents to structured MCP tools.  Returns (intent_to_tool_name,
    tools_registry_list).
    """
    intent_to_tool: dict[str, str] = {}
    registry: list[dict[str, Any]] = []

    for intent in sorted(set(intents)):
        domain = infer_domain(intent)
        clean_intent = sanitize_identifier(intent)
        tool_name = f"{domain}_{clean_intent}"
        risk_level, requires_confirmation = infer_risk_profile(intent)
        readable_action = clean_intent.replace("_", " ")

        intent_to_tool[intent] = tool_name
        registry.append(
            {
                "name": tool_name,
                "domain": domain,
                "original_intent": intent,
                "description": (
                    f"Handle customer banking request related to '{readable_action}' "
                    f"within the {domain.replace('_', ' ')} domain."
                ),
                "risk_level": risk_level,
                "requires_confirmation": requires_confirmation,
                "input_schema": build_input_schema(intent, domain),
            }
        )

    assert len(set(intent_to_tool.values())) == len(
        set(intents)
    ), "Duplicate tool names detected!"
    return intent_to_tool, registry


# ---------------------------------------------------------------------------
# 3. Out-of-Scope (OOS) Dataset Generation (Strictly Disjoint Train vs Test)
# ---------------------------------------------------------------------------
def build_oos_train_examples() -> list[str]:
    """
    Build 250 diverse out-of-scope examples for Train/Val splits.  Includes general chat, non-banking tasks, and
    banking-word Hard Negatives.
    """
    general_chat = [
        "Hello, how are you doing today?",
        "Good morning! Can you help me out?",
        "Hey there, what can you do?",
        "Thanks a lot for your help!",
        "Goodbye, talk to you later.",
        "Who built you and how do you work?",
        "Tell me a quick joke to lighten the mood.",
        "What is the weather forecast in London tomorrow?",
        "Can you summarize the plot of Inception?",
        "Write a polite email declining a job interview.",
        "Translate 'good evening' into Japanese.",
        "What are three healthy breakfast ideas?",
        "How many kilometers are in 15 miles?",
        "Who won the FIFA World Cup in 2022?",
        "Give me a motivational quote for Monday morning.",
        "Can you proofread this paragraph for grammar mistakes?",
        "What is the capital city of Norway?",
        "Recommend a good sci-fi novel from the last decade.",
        "How long does it take to boil a soft-boiled egg?",
        "What is the difference between a hurricane and a typhoon?",
        "Help me plan a 3-day itinerary for Rome.",
        "Why is the sky blue during the daytime?",
        "Can you write a short haiku about autumn rain?",
        "What time is it right now in Tokyo?",
        "Suggest five playlist names for coding late at night.",
        "How do I tie a Windsor knot for a necktie?",
        "What are the main causes of the French Revolution?",
        "Explain photosynthesis in two simple sentences.",
        "Can you generate a random 12-character password?",
        "What is the boiling point of water at high altitude?",
        "List the planets in our solar system in order.",
        "How do I remove a coffee stain from a white cotton shirt?",
        "Give me five tips for improving public speaking skills.",
        "What does the acronym HTTP stand for?",
        "Can you help me brainstorm names for a coffee shop?",
        "How many days are there in a leap year?",
        "What is the largest ocean on Earth?",
        "Explain the rules of chess castling.",
        "Write a birthday wish for my older brother.",
        "Just testing if this chat interface works.",
    ]

    hard_negatives = [
        "Which graphics card is best for running local LLMs under 500 dollars?",
        "My SD card is not showing up on Ubuntu, how do I mount it?",
        "How do I transfer large video files from my Android phone to Linux?",
        "Can I transfer my Steam game saves to a new hard drive?",
        "What is the pinout diagram for an Arduino Uno board?",
        "How do I pin a repository to the top of my GitHub profile?",
        "My laptop battery won't charge past 80 percent, is that normal?",
        "How long does it take to fully charge an electric scooter?",
        "Can you help me balance this chemical equation: Fe + O2 -> Fe2O3?",
        "What exercises improve core balance for runners?",
        "Where is a nice quiet river bank for camping near the mountains?",
        "How do I set up a word bank for an English vocabulary quiz?",
        "My Pokémon trading card got bent in the mail, can I flatten it?",
        "How do I design a minimalist business card in Figma?",
        "Explain heat transfer by conduction, convection, and radiation.",
        "Why did my Wi-Fi router drop the connection after a firmware update?",
        "How do I verify the SHA-256 checksum of an ISO file?",
        "What is the exchange rate between calories and kilojoules?",
        "How does gas exchange happen inside human lung alveoli?",
        "My Python script throws a declined connection error on localhost port 5432.",
        "How do I cancel a running Docker build in the terminal?",
        "Can I revert a Git commit without losing my local file changes?",
        "Why is my PostgreSQL query still pending after five minutes?",
        "How do I edit my personal details on my LinkedIn resume?",
        "Where can I check the delivery estimate for my Amazon headphones?",
        "My Bluetooth speaker is not working after pairing with my tablet.",
        "How do I activate a Windows 11 product key via command prompt?",
        "What is the age limit for getting a driver's license in Germany?",
        "How do I delete my Instagram account permanently?",
        "Why did my SSH authentication fail even with the right passcode?",
        "Explain the difference between synchronous and asynchronous execution.",
        "How do I limit CPU usage for a background systemd service?",
        "Can you convert 42 degrees Celsius to Fahrenheit?",
        "My SIM card has no signal after crossing the border.",
        "How do I block spam calls on an Android smartphone?",
        "What is the entry fee for visiting the Louvre museum in Paris?",
        "Why is my screen brightness changing automatically on Ubuntu?",
        "How do I refund a game I bought less than two hours ago on Steam?",
        "My wireless mouse stopped responding right after a software update.",
        "How do I recover a lost or stolen bicycle using its serial number?",
        "Can I top up the coolant level in my car radiator myself?",
        "How do I change the PIN lock screen on my Xiaomi tablet?",
        "Why was my pull request rejected by the CI pipeline?",
        "What countries support Starlink residential internet right now?",
        "How do I check the arrival time of flight BA249?",
        "Can you explain how contactless NFC tags work inside smartphones?",
        "My camera lens shows a wrong focus distance in manual mode.",
        "How do I terminate a frozen Linux process using kill -9?",
        "Why is my internet speed rate lower than what my ISP promised?",
        "How do I link my GitHub account with VS Code?",
    ]

    coding_topics = [
        "Python list comprehensions",
        "Docker Compose networking",
        "PostgreSQL indexing",
        "FastAPI dependency injection",
        "Git interactive rebase",
        "Linux cron jobs",
        "PyTorch LoRA fine-tuning",
        "REST API pagination",
        "async/await in JavaScript",
        "CSS Flexbox alignment",
    ]
    coding_templates = [
        "Explain how {item} works with a short example.",
        "What are the most common mistakes beginners make with {item}?",
        "Give me a quick cheat sheet for {item}.",
        "How can I debug performance issues related to {item}?",
    ]

    science_topics = [
        "black hole event horizons",
        "CRISPR gene editing",
        "quantum entanglement",
        "lithium-ion battery degradation",
        "plate tectonics",
        "mRNA vaccines",
        "superconductors",
        "neural plasticity",
        "solar wind flares",
        "carbon dating",
    ]
    science_templates = [
        "Explain the core principle behind {item} in plain English.",
        "What is a recent breakthrough in {item}?",
        "Why is {item} important in modern science?",
        "Summarize how {item} works for a high school student.",
    ]

    travel_cities = [
        "Lisbon",
        "Kyoto",
        "Istanbul",
        "Prague",
        "Seoul",
        "Vienna",
        "Barcelona",
        "Cairo",
        "Montreal",
        "Edinburgh",
    ]
    travel_templates = [
        "What are the top three landmarks to visit in {item}?",
        "When is the best month of the year to travel to {item}?",
        "Recommend two traditional dishes I should try in {item}.",
        "How is the public transit system in {item} for tourists?",
    ]

    cooking_dishes = [
        "homemade lasagna",
        "chicken biryani",
        "sourdough bread",
        "margherita pizza",
        "shakshuka",
        "pad thai",
        "beef stroganoff",
        "lentil soup",
        "tiramisu",
        "falafel wraps",
    ]
    cooking_templates = [
        "What ingredients do I need to cook {item} at home?",
        "How long does it take to prepare {item} from scratch?",
        "Give me a quick tip to make {item} taste much better.",
        "Can I make a vegetarian version of {item}?",
    ]

    generated: list[str] = []
    for templates, items in (
        (coding_templates, coding_topics),
        (science_templates, science_topics),
        (travel_templates, travel_cities),
        (cooking_templates, cooking_dishes),
    ):
        for tmpl in templates:
            for item in items:
                generated.append(tmpl.format(item=item))

    all_train_oos = general_chat + hard_negatives + generated
    assert (
        len(all_train_oos) == 250
    ), f"Expected 250 train OOS examples, got {len(all_train_oos)}"
    return all_train_oos


def build_oos_test_examples() -> list[str]:
    """
    Build 100 unseen out-of-scope examples strictly disjoint from train/val templates & topics.
    """
    unseen_chat = [
        "Yo, anyone awake?",
        "Appreciate the assistance, cheers!",
        "Can you solve 144 divided by 12 plus 7?",
        "Draft a two-sentence bio for a data analyst portfolio.",
        "What is the tallest mountain in Africa?",
        "How many strings does a standard acoustic guitar have?",
        "Who painted Starry Night?",
        "What year did the Apollo 11 moon landing happen?",
        "Explain what an idiom is and give one example.",
        "How do you say 'thank you very much' in German?",
        "Suggest a good stretching routine after sitting at a desk all day.",
        "What is the freezing point of ethanol?",
        "Name three classic movies directed by Christopher Nolan.",
        "Why do onions make your eyes water when chopped?",
        "Help me write a concise LinkedIn headline for an AI engineer.",
        "What is the difference between RAM and SSD storage?",
        "How many players are on a basketball court at the same time?",
        "Give me a simple riddle to ask my friends.",
        "What does the Latin phrase 'carpe diem' mean?",
        "Good night, see you tomorrow!",
    ]

    unseen_hard_negatives = [
        "My capture card has audio lag when recording gameplay in OBS.",
        "Can I use a microSD card to expand storage on a Nintendo Switch?",
        "How do I transfer a WordPress site to a different web host?",
        "Explain how heat sinks transfer thermal energy away from a CPU.",
        "Where is the reset pin located on a TP-Link wireless router?",
        "How do I pin an application shortcut to the Ubuntu dock?",
        "Why does my phone take four hours to charge overnight?",
        "What is the electrical charge of a single proton?",
        "How do I fix white balance on raw photos in Lightroom?",
        "Is a balanced binary search tree faster than a linked list?",
        "We walked along the south bank of the Thames last weekend.",
        "How do I build a question bank inside Moodle LMS?",
        "My greeting card design looks blurry when exported as PNG.",
        "How do I verify an SSL certificate using OpenSSL in bash?",
        "Can you explain equivalent exchange in thermodynamics?",
        "My Docker container keeps failing with exit code 137.",
        "How do I cancel an active print job stuck in CUPS on Linux?",
        "Why is my Gradle sync still pending in Android Studio?",
        "My delivery package from FedEx says arrived, but nothing is at the door.",
        "How do I activate dark mode across all websites in Firefox?",
        "My laptop keyboard stopped working right after spilling water.",
        "How do I delete my old Reddit account and clear comments?",
        "Why did my Wi-Fi passcode stop working after a router reboot?",
        "Can you convert 75 miles per hour into meters per second?",
        "My eSIM profile won't install on my new phone.",
        "How do I get a refund for a delayed train ticket on Amtrak?",
        "What is the membership fee for a local climbing gym usually?",
        "How do I change the lock screen PIN on a Google TV?",
        "How do I link my custom domain to GitHub Pages?",
        "My smart watch shows the wrong heart rate during sprinting.",
    ]

    hardware_items = [
        "mechanical keyboards",
        "OLED monitors",
        "NVMe Gen4 drives",
        "Raspberry Pi 5",
        "noise-canceling headphones",
    ]
    hardware_templates = [
        "What should I look for before buying {item}?",
        "Compare the pros and cons of {item} for daily work.",
        "How long do {item} typically last with regular use?",
        "Are {item} worth upgrading to in 2026?",
        "How do I clean and maintain {item} properly?",
    ]

    history_items = [
        "the Silk Road",
        "the Library of Alexandria",
        "the Printing Press",
        "the Industrial Revolution",
        "the Space Race",
    ]
    history_templates = [
        "Give me a three-sentence overview of {item}.",
        "How did {item} change global communication or trade?",
        "Who were the key figures associated with {item}?",
        "What century did {item} reach its peak?",
        "Why do historians consider {item} a turning point?",
    ]

    generated: list[str] = []
    for templates, items in (
        (hardware_templates, hardware_items),
        (history_templates, history_items),
    ):
        for tmpl in templates:
            for item in items:
                generated.append(tmpl.format(item=item))

    all_test_oos = unseen_chat + unseen_hard_negatives + generated
    assert (
        len(all_test_oos) == 100
    ), f"Expected 100 test OOS examples, got {len(all_test_oos)}"
    return all_test_oos


# ---------------------------------------------------------------------------
# 4. Normalization, Deduplication & Leakage Prevention
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        key = normalize_text(rec["query"])
        if key and key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare BANKING77 + OOS dataset and MCP tools registry."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory where tools_registry.json, label_map.json, and JSONL splits will be saved.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Fraction of training data reserved for stratified validation/calibration.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    args = parser.parse_args()

    random.seed(args.seed)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load raw BANKING77 splits
    raw_train, raw_test = load_banking77_splits()
    all_intents = sorted(
        {r["intent"] for r in raw_train} | {r["intent"] for r in raw_test}
    )
    print(f"[INFO] Found {len(all_intents)} unique BANKING77 intents.")

    # 2. Generate MCP tools registry
    intent_to_tool, tools_registry = build_tools_registry(all_intents)
    tool_to_domain = {t["name"]: t["domain"] for t in tools_registry}

    registry_payload = {
        "schema_version": "1.0.0",
        "source_dataset": "BANKING77",
        "total_tools": len(tools_registry),
        "out_of_scope_label": OOS_LABEL,
        "tools": tools_registry,
    }
    registry_path = out_dir / "tools_registry.json"
    registry_path.write_text(
        json.dumps(registry_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Build ordered 78-class label map (77 tools + out_of_scope)
    ordered_choices = [t["name"] for t in tools_registry] + [OOS_LABEL]
    label_map = {
        "num_classes": len(ordered_choices),
        "choices": ordered_choices,
        "tool_to_id": {name: idx for idx, name in enumerate(ordered_choices)},
        "id_to_tool": {str(idx): name for idx, name in enumerate(ordered_choices)},
    }
    (out_dir / "label_map.json").write_text(
        json.dumps(label_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Map BANKING77 records to unified schema
    def map_banking_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
        mapped = []
        for r in rows:
            tool_name = intent_to_tool[r["intent"]]
            mapped.append(
                {
                    "query": r["text"],
                    "tool_name": tool_name,
                    "original_intent": r["intent"],
                    "domain": tool_to_domain[tool_name],
                    "is_out_of_scope": False,
                }
            )
        return mapped

    train_pool = map_banking_rows(raw_train)
    test_pool = map_banking_rows(raw_test)

    # 5. Append strictly disjoint out_of_scope examples
    oos_train_rows = [
        {
            "query": q,
            "tool_name": OOS_LABEL,
            "original_intent": OOS_LABEL,
            "domain": OOS_LABEL,
            "is_out_of_scope": True,
        }
        for q in build_oos_train_examples()
    ]
    oos_test_rows = [
        {
            "query": q,
            "tool_name": OOS_LABEL,
            "original_intent": OOS_LABEL,
            "domain": OOS_LABEL,
            "is_out_of_scope": True,
        }
        for q in build_oos_test_examples()
    ]

    train_pool.extend(oos_train_rows)
    test_pool.extend(oos_test_rows)

    # 6. Deduplicate and remove any train queries that leak into official test split
    test_records = deduplicate_records(test_pool)
    test_norm_set = {normalize_text(r["query"]) for r in test_records}

    train_dedup = deduplicate_records(train_pool)
    leaked_count = sum(
        1 for r in train_dedup if normalize_text(r["query"]) in test_norm_set
    )
    train_clean = [
        r for r in train_dedup if normalize_text(r["query"]) not in test_norm_set
    ]
    if leaked_count > 0:
        print(
            f"[INFO] Removed {leaked_count} exact duplicate queries overlapping with test split."
        )

    # 7. Stratified split into train (90%) and val (10%) for calibration
    labels = [r["tool_name"] for r in train_clean]
    train_records, val_records = train_test_split(
        train_clean,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=labels,
    )

    # Shuffle deterministically and assign clean IDs
    for split_name, records in (
        ("train", train_records),
        ("val", val_records),
        ("test", test_records),
    ):
        random.shuffle(records)
        for idx, rec in enumerate(records, start=1):
            rec["id"] = f"{split_name}_{idx:05d}"

    # 8. Strict integrity assertions (zero leakage & full class coverage)
    train_set = {normalize_text(r["query"]) for r in train_records}
    val_set = {normalize_text(r["query"]) for r in val_records}
    test_set = {normalize_text(r["query"]) for r in test_records}

    assert train_set.isdisjoint(val_set), "Data leakage detected between train and val!"
    assert train_set.isdisjoint(
        test_set
    ), "Data leakage detected between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage detected between val and test!"

    expected_classes = set(ordered_choices)
    for name, recs in (
        ("train", train_records),
        ("val", val_records),
        ("test", test_records),
    ):
        present = {r["tool_name"] for r in recs}
        missing = expected_classes - present
        assert not missing, f"Split '{name}' is missing classes: {missing}"

    # 9. Export JSONL files
    write_jsonl(out_dir / "train.jsonl", train_records)
    write_jsonl(out_dir / "val.jsonl", val_records)
    write_jsonl(out_dir / "test.jsonl", test_records)

    # 10. Print verification summary
    domain_counts = Counter(t["domain"] for t in tools_registry)
    print("\n=== Dataset Preparation Summary ===")
    print(f"Tools Registry : {registry_path} ({len(tools_registry)} MCP tools)")
    print(f"Total Choices  : {len(ordered_choices)} (77 tools + {OOS_LABEL})")
    print(
        f"Train Split    : {len(train_records):,} rows "
        f"(OOS: {sum(r['is_out_of_scope'] for r in train_records)})"
    )
    print(
        f"Val Split      : {len(val_records):,} rows "
        f"(OOS: {sum(r['is_out_of_scope'] for r in val_records)})"
    )
    print(
        f"Test Split     : {len(test_records):,} rows "
        f"(OOS: {sum(r['is_out_of_scope'] for r in test_records)})"
    )
    print("Domains Breakdown:")
    for domain, count in sorted(domain_counts.items()):
        print(f"  - {domain:<12}: {count} tools")
    print("[OK] Zero data leakage verified across train/val/test.")


if __name__ == "__main__":
    main()
