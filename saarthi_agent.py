import base64
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import streamlit as st

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
]

# Words that must never be treated as part of a student's name
NOT_NAMES = {
    "student", "students", "data", "survey", "saarthi",
    "good", "class", "the", "and",
}

INVALID_NAME_MARKERS = {".", "-", "good", "saarthi student data survey (2026-27)"}


def get_api_key():
    key = ""
    try:
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        key = ""
    if not key:
        key = str(os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to .streamlit/secrets.toml (local) "
            "or Streamlit Cloud App Settings -> Secrets."
        )
    return key


def ask(body):
    api_key = get_api_key()
    errors = []
    for model in MODELS:
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            json.dumps(body).encode("utf-8"),
            {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.load(r)
                candidates = data.get("candidates") or []
                if not candidates or "content" not in candidates[0]:
                    errors.append(f"{model}: empty response")
                    continue
                return candidates[0]["content"], model
        except urllib.error.HTTPError as e:
            errors.append(f"{model}: HTTP {e.code} {e.read().decode('utf-8', 'ignore')[:180]}")
        except Exception as e:
            errors.append(f"{model}: {e}")
    raise RuntimeError("\n".join(errors))


# ---------- data ----------
def number(value):
    v = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(v) else float(v)


def clean(value):
    s = "" if value is None else str(value).strip()
    return "" if s.lower() in ("", "nan", "none", "-") else s


def is_exempt_category(category):
    low = str(category or "").lower()
    return any(w in low for w in ("sport", "intern", "working"))


def normalize_category(raw_cat):
    low = str(raw_cat or "").lower()
    if "sport" in low:
        return "Sports Representative"
    if "intern" in low or "working" in low:
        return "Intern / Working"
    return "Regular Student"


def build_rows(df):
    """Every student is kept. A missing value stays None (unknown), never 0."""
    rows = {}
    for i, rec in enumerate(df.to_dict("records"), 1):
        att = number(rec.get("attendance_percent"))
        cg = number(rec.get("cgpa"))
        bk = number(rec.get("backlogs"))
        if att is None and "Attendance %" in rec:
            att = number(str(rec.get("Attendance %", "")).replace("%", "").strip())
        if cg is None and "CGPA" in rec:
            cg = number(rec.get("CGPA"))
        if bk is None and "Backlogs" in rec:
            raw_bk = str(rec.get("Backlogs", "")).strip().lower()
            bk = 0.0 if raw_bk == "none" else number(raw_bk)

        raw_cat = clean(rec.get("student_category") or rec.get("Student Category"))
        category = normalize_category(raw_cat)
        exempt = bool(rec.get("attendance_exempt")) or is_exempt_category(category)

        risk = str(rec.get("predicted_risk") or "").strip().title()
        risk_score = number(rec.get("risk_score"))
        if risk not in ("High", "Medium", "Low") and None not in (att, cg, bk):
            computed = (
                min(bk, 3) * 20
                + min(max(7.5 - cg, 0) * 6, 30)
                + (0 if exempt else min(max(75 - att, 0) * 0.75, 30))
            )
            risk_score = round(computed, 1)
            risk = "High" if computed >= 60 else "Medium" if computed >= 30 else "Low"
        elif risk not in ("High", "Medium", "Low"):
            risk = "Not scored"

        reasons = []
        if att is not None and att < 75 and not exempt:
            reasons.append("attendance below 75%")
        if cg is not None and cg < 7.5:
            reasons.append("CGPA below 7.5")
        if bk:
            reasons.append(f"{bk:g} backlog(s)")

        flags = clean(rec.get("Review flags") or rec.get("review_flags")).lower()
        raw_name = clean(rec.get("name") or rec.get("Name"))
        invalid_name = "invalid name" in flags or raw_name.lower() in INVALID_NAME_MARKERS
        name = (None if invalid_name else raw_name) or f"Student {i}"

        roll = clean(rec.get("student_id") or rec.get("Roll Number") or rec.get("rollNumber"))
        class_name = clean(rec.get("class_name") or rec.get("Class") or rec.get("className"))
        department = clean(rec.get("department") or rec.get("Degree") or rec.get("degree"))

        rows[f"S{i}"] = dict(
            name=name,
            roll=roll,
            class_name=class_name,
            department=department,
            category=category,
            attendance_exempt=exempt,
            attendance=att,
            cgpa=cg,
            backlogs=bk,
            risk=risk,
            risk_score=risk_score,
            reasons=reasons,
        )
    return rows


def public(ref, r):
    """What may be sent to the AI: no name, no roll number."""
    return dict(ref=ref, **{k: v for k, v in r.items() if k not in ("name", "roll")})


def mask(text, rows):
    """Swap names and roll numbers typed by the teacher for codes."""
    for ref, r in rows.items():
        if r["roll"]:
            text = re.sub(
                rf"\broll(?:\s*(?:no\.?|number))?\s*{re.escape(r['roll'])}\b",
                lambda m, ref=ref: ref,
                text,
                flags=re.I,
            )

    keys = {}
    for ref, r in rows.items():
        parts = [
            p
            for p in re.split(r"[\s.]+", r["name"])
            if len(p) >= 3 and p.lower() not in NOT_NAMES
        ]
        for key in {r["name"], *parts}:
            if sum(c.isalpha() for c in key) >= 3 and key.lower() not in NOT_NAMES:
                keys.setdefault(key.lower(), []).append(ref)

    found = {}

    def swap(m):
        refs = keys[m.group(0).lower()]
        token = f"\x00{len(found)}\x00"
        found[token] = refs[0] if len(refs) == 1 else "(one of " + ", ".join(refs) + ")"
        return token

    if keys:
        pattern = "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))
        text = re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", swap, text, flags=re.I)

    for token, value in found.items():
        text = text.replace(token, value)
    return text


def unmask(text, rows):
    return re.sub(
        r"\bS\d+\b",
        lambda m: rows[m[0]]["name"] if m[0] in rows else m[0],
        text,
    )


# ---------- tools: Python does all the maths ----------
def query_students(rows, a):
    hits = []
    for ref, r in rows.items():
        def below(k, limit):
            return r[k] is not None and r[k] < limit

        if "refs" in a and ref not in a["refs"]:
            continue
        if "attendance_below" in a and not below("attendance", a["attendance_below"]):
            continue
        if "cgpa_below" in a and not below("cgpa", a["cgpa_below"]):
            continue
        if "min_backlogs" in a and not (r["backlogs"] is not None and r["backlogs"] >= a["min_backlogs"]):
            continue
        if "risk_level" in a and r["risk"] != a["risk_level"]:
            continue
        if "category" in a and normalize_category(a["category"]) != normalize_category(r["category"]):
            continue
        if any(
            k in a and r[k].lower() != str(a[k]).lower()
            for k in ("class_name", "department")
        ):
            continue
        if a.get("missing_data") and None not in (r["attendance"], r["cgpa"], r["backlogs"]):
            continue
        hits.append((ref, r))

    key = a.get("sort_by")
    if key and key in ("attendance", "cgpa", "backlogs", "risk_score"):
        known = [h for h in hits if h[1][key] is not None]
        known.sort(key=lambda h: h[1][key], reverse=bool(a.get("descending")))
        hits = known + [h for h in hits if h[1][key] is None]

    limit = a.get("limit")
    shown = hits[: int(limit)] if limit is not None else hits
    return {"total_matches": len(hits), "students": [public(*h) for h in shown]}


def summarize(rows, a):
    by = a.get("group_by")
    valid_groups = ("class_name", "department", "category", "risk")
    group_key = by if by in valid_groups else None
    groups = {}
    for r in rows.values():
        label = (r[group_key] or "Unspecified") if group_key else "everyone"
        groups.setdefault(label, []).append(r)

    out = []
    for name, g in groups.items():
        att = [r["attendance"] for r in g if r["attendance"] is not None]
        cg = [r["cgpa"] for r in g if r["cgpa"] is not None]
        out.append(
            dict(
                group=name,
                students=len(g),
                average_attendance=round(sum(att) / len(att), 1) if att else None,
                attendance_unknown=len(g) - len(att),
                below_75=sum(x < 75 for x in att),
                average_cgpa=round(sum(cg) / len(cg), 2) if cg else None,
                high_risk=sum(r["risk"] == "High" for r in g),
                not_scored=sum(r["risk"] == "Not scored" for r in g),
            )
        )
    return {"groups": out}


def draft_messages(rows, a, goal, drafts):
    allowed = set(re.findall(r"\d+(?:\.\d+)?", goal))
    skipped = []
    for d in a.get("messages", []):
        ref, text = d.get("ref"), d.get("text", "")
        r = rows.get(ref)
        if not r:
            continue
        own = re.sub(r"\{\w+\}|\bS\d+\b", "", text)
        if set(re.findall(r"\d+(?:\.\d+)?", own)) - allowed:
            skipped.append({"ref": ref, "why": "use placeholders, do not type numbers"})
            continue
        if r["attendance_exempt"] and "{attendance}" in text:
            skipped.append({"ref": ref, "why": "attendance exempt, do not mention attendance"})
            continue
        missing = [
            k
            for k in ("attendance", "cgpa", "backlogs")
            if "{%s}" % k in text and r[k] is None
        ]
        if missing:
            skipped.append({"ref": ref, "why": "unknown value: " + ", ".join(missing)})
            continue
        for k in ("name", "attendance", "cgpa", "backlogs"):
            v = r[k]
            text = text.replace("{%s}" % k, f"{v:g}" if isinstance(v, float) else str(v))
        drafts[ref] = text
    return {"drafted": list(drafts), "skipped": skipped}


def tool(name, desc, props, required=()):
    return {
        "name": name,
        "description": desc,
        "parameters": {
            "type": "OBJECT",
            "properties": props,
            "required": list(required),
        },
    }


S, N, B = {"type": "STRING"}, {"type": "NUMBER"}, {"type": "BOOLEAN"}


def choice(*values):
    return {"type": "STRING", "enum": list(values)}


TOOLS = [
    tool(
        "query_students",
        "List, filter, sort or look up students. No filters returns everyone.",
        {
            "refs": {"type": "ARRAY", "items": S},
            "attendance_below": N,
            "cgpa_below": N,
            "min_backlogs": N,
            "risk_level": choice("High", "Medium", "Low", "Not scored"),
            "class_name": S,
            "department": S,
            "category": choice("Regular Student", "Sports Representative", "Intern / Working"),
            "missing_data": B,
            "sort_by": choice("attendance", "cgpa", "backlogs", "risk_score"),
            "descending": B,
            "limit": N,
        },
    ),
    tool(
        "summarize",
        "Counts and averages, for the whole selection or per group.",
        {"group_by": choice("class_name", "department", "category", "risk")},
    ),
    tool(
        "draft_messages",
        "Draft a supportive message for each student, written for that student's situation. "
        "Use the placeholders {name} {attendance} {cgpa} {backlogs}. Never mention risk or scores.",
        {
            "messages": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {"ref": S, "text": S},
                    "required": ["ref", "text"],
                },
            }
        },
        ["messages"],
    ),
]

SYSTEM = (
    "You are Saarthi, an assistant for a college teacher. Get every fact about students from the tools; "
    "never calculate or guess yourself. Refer to students only by ref, such as S1. A null value means unknown: "
    "say so, never treat it as zero. The risk level is a rule-based prototype score, not a prediction. "
    "When you name a student as needing help, give the reasons and one next step for the teacher. "
    "Draft messages only if asked. If the data cannot answer (for example why someone is absent), say you do not have it. "
    "When asked about one student, give attendance, CGPA, backlogs, the reasons, how this compares with the "
    "average from summarize, and one next step. Do not add, subtract or count yourself. "
    "For general teaching requests you may give advice, and say it is general advice. Use short, plain English."
)


def transcribe(audio):
    """Turn a voice question into text. Raw audio goes to Gemini, so avoid speaking names aloud."""
    content, _ = ask(
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": "Write down exactly what is said. Return only the words. "
                            "If nothing is said, return nothing."
                        },
                        {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(audio).decode()}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0},
        }
    )
    return " ".join(p.get("text", "") for p in content.get("parts", []) if not p.get("thought")).strip()


def unverified(answer, facts):
    """Numbers in the answer that appear in neither the data results nor the teacher's words."""
    def numbers(text):
        text = re.sub(r"\bS\d+\b", "", text)
        text = re.sub(r"(?m)^\s*\d+[.)]\s", "", text)
        return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)}

    return sorted(numbers(answer) - numbers(facts) - {75.0, 7.5})


def run_agent(goal, rows, past, steps, facts, tables):
    history = []
    for q, a in past:
        history += [
            {"role": "user", "parts": [{"text": q}]},
            {"role": "model", "parts": [{"text": a}]},
        ]
    history.append({"role": "user", "parts": [{"text": goal}]})
    asked = " ".join([q for q, _ in past] + [goal])
    drafts = {}

    for _ in range(6):
        content, model = ask(
            {
                "systemInstruction": {"parts": [{"text": SYSTEM}]},
                "generationConfig": {"temperature": 0},
                "contents": history,
                "tools": [{"functionDeclarations": TOOLS}],
            }
        )
        history.append(content)
        parts = content.get("parts", [])
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            text = " ".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            return text or "I could not answer that. Please ask in another way.", drafts

        replies = []
        for c in calls:
            name, a = c["name"], c.get("args", {})
            if name == "query_students":
                result = query_students(rows, a)
                steps.append(f"Searched with {a or 'no filters'}: {result['total_matches']} found ({model})")
                tables.append([s["ref"] for s in result["students"]])
            elif name == "summarize":
                result = summarize(rows, a)
                steps.append(f"Summarised by {a.get('group_by', 'everyone')} ({model})")
                tables.append(result["groups"])
            elif name == "draft_messages":
                result = draft_messages(rows, a, asked, drafts)
                steps.append(f"Drafts ready: {len(drafts)}, skipped: {len(result['skipped'])} ({model})")
            else:
                result = {"error": "unknown tool"}
            facts.append(json.dumps(result))
            reply = {"name": name, "response": result}
            if "id" in c:
                reply["id"] = c["id"]
            replies.append({"functionResponse": reply})
        history.append({"role": "user", "parts": replies})

    return "I stopped after 6 steps. Please ask a smaller question.", drafts


# ---------- saved history (stays on this computer) ----------
HISTORY_DIR = Path(__file__).parent / ".saarthi_history"


def current_user():
    return str(
        st.session_state.get("teacher_uid")
        or st.session_state.get("teacher_id")
        or "default"
    )


def history_file(user):
    return HISTORY_DIR / (hashlib.sha256(user.encode()).hexdigest()[:16] + ".json")


def load_history(user):
    try:
        return json.loads(history_file(user).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_history(user, saved):
    try:
        HISTORY_DIR.mkdir(exist_ok=True)
        (HISTORY_DIR / ".gitignore").write_text("*\n", encoding="utf-8")
        history_file(user).write_text(json.dumps(saved, default=str), encoding="utf-8")
    except OSError:
        pass


# ---------- look: neo brutalism scoped to Action Agent ----------
STYLE = """<style>
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button {
    background:#fff !important;
    color:#14142B !important;
    border:3px solid #14142B !important;
    border-radius:6px !important;
    box-shadow:4px 4px 0 #14142B !important;
    font-weight:700 !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button:hover {
    transform:translate(-2px,-2px);
    box-shadow:6px 6px 0 #14142B !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background:#FF90E8 !important;
    color:#14142B !important;
}
[data-testid="stMainBlockContainer"] .st-key-ex0 [data-testid="stButton"] button { background:#FFDE59 !important; }
[data-testid="stMainBlockContainer"] .st-key-ex1 [data-testid="stButton"] button { background:#7DF9C0 !important; }
[data-testid="stMainBlockContainer"] .st-key-ex2 [data-testid="stButton"] button { background:#8CD3FF !important; }
[data-testid="stMainBlockContainer"] .st-key-ex3 [data-testid="stButton"] button { background:#FF90E8 !important; }
[data-testid="stMainBlockContainer"] .st-key-history_toggle [data-testid="stButton"] button { background:#FFDE59 !important; }
.st-key-agent_title {
    background:#FF90E8;
    border:3.5px solid #14142B;
    box-shadow:6px 6px 0 #14142B;
    padding:16px 22px;
    margin-bottom:14px;
}
.st-key-agent_title * { color:#14142B !important; }
.st-key-history_panel {
    background:#8CD3FF;
    border:3.5px solid #14142B;
    box-shadow:6px 6px 0 #14142B;
    padding:14px;
}
.st-key-history_panel * { color:#14142B !important; }
[data-testid="stChatMessage"] {
    background:#fff !important;
    border:3px solid #14142B;
    border-radius:8px;
    box-shadow:5px 5px 0 #14142B;
    margin-bottom:14px;
    color:#14142B !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background:#FFDE59 !important;
}
[data-testid="stChatInput"] > div {
    background:#fff !important;
    border:3.5px solid #14142B !important;
    border-radius:8px !important;
    box-shadow:5px 5px 0 #14142B;
}
[data-testid="stMainBlockContainer"] textarea {
    border:2.5px solid #14142B !important;
    background:#fff !important;
    color:#14142B !important;
}
</style>"""


# ---------- screen ----------
def select_all(keys):
    for key in keys:
        st.session_state[key] = True


def draft_panel(i, turn, rows):
    """Drafts with Select all and Submit. Download approved drafts as CSV."""
    drafts = turn["drafts"]
    edits = turn.setdefault("edits", {})
    approved = turn.setdefault("approved", {})
    ok_keys = [f"ok_{i}_{ref}" for ref in drafts]

    for ref, text in drafts.items():
        st.session_state.setdefault(f"msg_{i}_{ref}", edits.get(ref, text))
        st.session_state.setdefault(f"ok_{i}_{ref}", approved.get(ref, False))

    st.button("Select all", key=f"all_{i}", on_click=select_all, args=(ok_keys,))
    for ref in drafts:
        edits[ref] = st.text_area(f"{rows[ref]['name']} (Roll: {rows[ref]['roll'] or '—'})", key=f"msg_{i}_{ref}")
        approved[ref] = st.checkbox("Approve", key=f"ok_{i}_{ref}")

    chosen = [
        dict(
            name=rows[ref]["name"],
            roll=rows[ref]["roll"],
            message=st.session_state[f"msg_{i}_{ref}"],
        )
        for ref in drafts
        if st.session_state.get(f"ok_{i}_{ref}")
    ]
    if st.button(f"Submit selected ({len(chosen)})", key=f"send_{i}", type="primary", disabled=not chosen):
        turn["submitted"] = chosen

    done = turn.get("submitted")
    if done:
        if done != chosen:
            st.warning("You changed the selection or a message. Press Submit again.")
        else:
            st.success(f"{len(done)} message(s) ready. They have NOT been sent automatically. Download and send them yourself.")
            st.download_button(
                "Download approved messages (CSV)",
                pd.DataFrame(done).to_csv(index=False).encode("utf-8-sig"),
                "approved_messages.csv",
                "text/csv",
                key=f"dl_{i}",
            )


def show_turn(key, t, rows):
    st.chat_message("user").write(unmask(t["masked_q"], rows))
    with st.chat_message("assistant"):
        st.markdown(unmask(t["masked_a"], rows))
        if t.get("unchecked"):
            st.warning(
                "Please double-check: these numbers did not come straight from the data results: "
                + ", ".join(f"{n:g}" for n in t["unchecked"])
            )
        with st.expander("How I got this"):
            for step in t.get("steps") or ["No student data was used."]:
                st.write(unmask(step, rows))
            for table in t.get("tables") or []:
                if table and isinstance(table[0], str):
                    table = [
                        {k: rows[r][k] for k in ("name", "class_name", "attendance", "cgpa", "backlogs", "risk")}
                        for r in table
                        if r in rows
                    ]
                if table:
                    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
        if t.get("drafts"):
            draft_panel(key, t, rows)


def new_chat(store):
    if store["chats"][store["active"]]:
        store["chats"].append([])
        store["active"] = len(store["chats"]) - 1


def open_chat(store, n):
    store["active"] = n


def toggle_history():
    st.session_state.show_history = not st.session_state.get("show_history", True)


def history_panel(store, data_id, rows):
    with st.container(key="history_panel"):
        st.markdown("**Chat History**")
        st.button("+ New chat", key="new_chat", on_click=new_chat, args=(store,), use_container_width=True)
        for n in range(len(store["chats"]) - 1, -1, -1):
            if store["chats"][n]:
                title = unmask(store["chats"][n][0]["masked_q"], rows)
                label = title[:30] + ("..." if len(title) > 30 else "")
                st.button(
                    label,
                    key=f"chat_{data_id}_{n}",
                    on_click=open_chat,
                    args=(store, n),
                    type="primary" if n == store["active"] else "secondary",
                    use_container_width=True,
                )


def render(df):
    """Upgraded Neo-Brutalist Saarthi Action Agent UI for the Teacher Portal."""
    st.markdown(STYLE, unsafe_allow_html=True)
    rows = build_rows(df)
    data_id = hashlib.md5(json.dumps(rows, default=str).encode("utf-8")).hexdigest()[:8]
    user = current_user()

    if st.session_state.get("history_user") != user:
        for k in [k for k in st.session_state if str(k).startswith(("msg_", "ok_"))]:
            del st.session_state[k]
        st.session_state.history_user = user
        st.session_state.history = load_history(user)

    saved = st.session_state.history
    store = saved.setdefault(data_id, {"chats": [[]], "active": 0})

    with st.container(key="agent_title"):
        st.subheader("SAARTHI ACTION AGENT")
        st.write(
            f"**{len(rows)} students loaded.** Typed names & roll numbers are masked with codes (`S1`, `S2`...) "
            "before calling Gemini. Draft messages require your approval before downloading."
        )

    st.button(
        "History",
        icon=":material/history:",
        key="history_toggle",
        on_click=toggle_history,
        help="Show or hide chat history",
    )

    if st.session_state.get("show_history", True):
        side, main = st.columns([1, 3], gap="medium")
        with side:
            history_panel(store, data_id, rows)
    else:
        main = st.container()

    active = store["active"]
    chat = store["chats"][active]

    try:
        value = st.chat_input("Ask about your students or ask me to draft supportive messages...", accept_audio=True)
    except TypeError:
        value = st.chat_input("Ask about your students or ask me to draft supportive messages...")

    with main:
        examples = [
            "Who needs my help first, and why?",
            "Compare the classes.",
            "Which students have missing data?",
            "Draft messages for students below 75% attendance.",
        ]
        picked = None
        cols = st.columns(2)
        for n, example in enumerate(examples):
            if cols[n % 2].button(example, key=f"ex{n}", use_container_width=True):
                picked = example

        question = picked
        if isinstance(value, str):
            question = value
        elif value is not None:
            question = value.text or ""
            if getattr(value, "audio", None) is not None:
                try:
                    with st.spinner("Transcribing voice note..."):
                        spoken = transcribe(value.audio.getvalue())
                        question = f"{question} {spoken}".strip()
                    if not question:
                        st.warning("I did not hear any words. Please try again.")
                except Exception as e:
                    st.error("Could not transcribe the recording.")
                    st.code(str(e))

        if question:
            turn = {"masked_q": mask(question, rows), "steps": [], "tables": [], "facts": []}
            with st.spinner("Saarthi Action Agent is checking your dataset..."):
                try:
                    past = [(t["masked_q"], t["masked_a"]) for t in chat[-4:]]
                    facts = [turn["masked_q"], str(len(rows))] + [
                        f for t in chat[-4:] for f in t.get("facts", [])
                    ]
                    old = len(facts)
                    turn["masked_a"], turn["drafts"] = run_agent(
                        turn["masked_q"], rows, past, turn["steps"], facts, turn["tables"]
                    )
                    turn["unchecked"] = unverified(turn["masked_a"], " ".join(facts))
                    turn["facts"] = [turn["masked_q"]] + facts[old:]
                    prefix = f"{data_id}_{active}_{len(chat)}_"
                    for k in [k for k in st.session_state if str(k).startswith((f"msg_{prefix}", f"ok_{prefix}"))]:
                        del st.session_state[k]
                    chat.append(turn)
                    save_history(user, saved)
                except Exception as e:
                    st.error("The Action Agent ran into an issue.")
                    st.code(str(e))
                else:
                    st.rerun()

        if not chat:
            st.info(
                "Ask a question above or tap one of the quick buttons to analyze attendance, CGPA, "
                "backlogs, class comparisons, or draft personalized supportive messages."
            )
        for i, t in enumerate(chat):
            show_turn(f"{data_id}_{active}_{i}", t, rows)

    save_history(user, saved)
