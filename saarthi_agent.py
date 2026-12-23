import json
import re
import urllib.error
import urllib.request

import pandas as pd
import streamlit as st

MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-flash-latest"]


def ask(body):
    errors = []
    for model in MODELS:
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "x-goog-api-key": st.secrets["GEMINI_API_KEY"],
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["candidates"][0]["content"]
        except urllib.error.HTTPError as e:
            errors.append(f"{model}: {e.code} {e.read().decode()[:200]}")
        except Exception as e:
            errors.append(f"{model}: {e}")
    raise RuntimeError("\n".join(errors))


# Words that must never be treated as part of a student's name
NOT_NAMES = {
    "student", "students", "data", "survey", "saarthi",
    "good", "class", "the", "and",
}


# ---------- data ----------
def number(value):
    v = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(v) else float(v)


def clean(value):
    s = "" if value is None else str(value).strip()
    return "" if s.lower() in ("", "nan", "none", "-") else s


def build_rows(df):
    """Every student is kept. A missing value stays None (unknown), never 0."""
    rows = {}
    for i, rec in enumerate(df.to_dict("records"), 1):
        att, cg, bk = (
            number(rec.get(k)) for k in ("attendance_percent", "cgpa", "backlogs")
        )
        category = clean(rec.get("student_category")) or "Regular"
        exempt = category in ("Sports Representative", "Intern/Working")
        risk = rec.get("predicted_risk")
        reasons = []

        if att is not None and att < 75 and not exempt:
            reasons.append("attendance below 75%")
        if cg is not None and cg < 7.5:
            reasons.append("CGPA below 7.5")
        if bk:
            reasons.append(f"{bk:g} backlog(s)")

        invalid_name = "invalid name" in clean(rec.get("Review flags")).lower()
        name = (None if invalid_name else clean(rec.get("name"))) or f"Student {i}"

        rows[f"S{i}"] = dict(
            name=name,
            roll=clean(rec.get("student_id")),
            class_name=clean(rec.get("class_name")),
            department=clean(rec.get("department")),
            category=category,
            attendance_exempt=exempt,
            attendance=att,
            cgpa=cg,
            backlogs=bk,
            risk=risk if risk in ("High", "Medium", "Low") else "Not scored",
            risk_score=number(rec.get("risk_score")),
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
        found[token] = (
            refs[0] if len(refs) == 1 else "(one of " + ", ".join(refs) + ")"
        )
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
        if "min_backlogs" in a and not (
            r["backlogs"] is not None and r["backlogs"] >= a["min_backlogs"]
        ):
            continue
        if "risk_level" in a and r["risk"] != a["risk_level"]:
            continue
        if "category" in a and r["category"] != a["category"]:
            continue
        if any(
            k in a and r[k].lower() != str(a[k]).lower()
            for k in ("class_name", "department")
        ):
            continue
        if a.get("missing_data") and None not in (
            r["attendance"],
            r["cgpa"],
            r["backlogs"],
        ):
            continue
        hits.append((ref, r))

    key = a.get("sort_by")
    if key:
        known = [h for h in hits if h[1][key] is not None]
        known.sort(key=lambda h: h[1][key], reverse=bool(a.get("descending")))
        hits = known + [h for h in hits if h[1][key] is None]

    shown = hits[: int(a.get("limit", len(hits)))]
    return {"total_matches": len(hits), "students": [public(*h) for h in shown]}


def summarize(rows, a):
    by = a.get("group_by")
    groups = {}
    for r in rows.values():
        groups.setdefault(r[by] if by else "everyone", []).append(r)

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
            skipped.append(
                {"ref": ref, "why": "attendance exempt, do not mention attendance"}
            )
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
            "category": choice("Regular", "Sports Representative", "Intern/Working"),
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
        (
            "Draft a message for each student, written for that student's situation. "
            "Use the placeholders {name} {attendance} {cgpa} {backlogs}. "
            "Never mention risk or scores."
        ),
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
    "For general teaching requests you may give advice, and say it is general advice. Use short, plain English."
)


def run_agent(goal, rows, past, steps):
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
        content = ask(
            {
                "systemInstruction": {"parts": [{"text": SYSTEM}]},
                "contents": history,
                "tools": [{"functionDeclarations": TOOLS}],
            }
        )
        history.append(content)
        parts = content.get("parts", [])
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            text = " ".join(
                p.get("text", "") for p in parts if not p.get("thought")
            ).strip()
            return text or "I could not answer that. Please ask in another way.", drafts

        replies = []
        for c in calls:
            name, a = c["name"], c.get("args", {})
            if name == "query_students":
                result = query_students(rows, a)
                steps.append(
                    f"Searched with {a or 'no filters'}: {result['total_matches']} found"
                )
            elif name == "summarize":
                result = summarize(rows, a)
                steps.append(f"Summarised by {a.get('group_by', 'everyone')}")
            elif name == "draft_messages":
                result = draft_messages(rows, a, asked, drafts)
                steps.append(
                    f"Drafts ready: {len(drafts)}, skipped: {len(result['skipped'])}"
                )
            else:
                result = {"error": "unknown tool"}

            reply = {"name": name, "response": result}
            if "id" in c:
                reply["id"] = c["id"]
            replies.append({"functionResponse": reply})
        history.append({"role": "user", "parts": replies})

    return "I stopped after 6 steps. Please ask a smaller question.", drafts


# ---------- screen ----------
def select_all(keys):
    for key in keys:
        st.session_state[key] = True


def draft_panel(i, turn, rows):
    """Drafts with Select all and Submit. Submit does not send: the data has no email or phone."""
    drafts = turn["drafts"]
    ok_keys = [f"ok_{i}_{ref}" for ref in drafts]
    st.button("Select all", key=f"all_{i}", on_click=select_all, args=(ok_keys,))

    for ref, text in drafts.items():
        st.text_area(rows[ref]["name"], text, key=f"msg_{i}_{ref}")
        st.checkbox("Approve", key=f"ok_{i}_{ref}")

    chosen = [
        dict(
            name=rows[ref]["name"],
            roll=rows[ref]["roll"],
            message=st.session_state[f"msg_{i}_{ref}"],
        )
        for ref in drafts
        if st.session_state.get(f"ok_{i}_{ref}")
    ]
    if st.button(
        f"Submit selected ({len(chosen)})",
        key=f"send_{i}",
        type="primary",
        disabled=not chosen,
    ):
        turn["submitted"] = chosen

    done = turn.get("submitted")
    if done:
        if done != chosen:
            st.warning("You changed the selection or a message. Press Submit again.")
        else:
            st.success(
                f"{len(done)} message(s) ready. They have NOT been sent. "
                "Download and send them yourself."
            )
            st.download_button(
                "Download approved messages",
                pd.DataFrame(done).to_csv(index=False).encode("utf-8-sig"),
                "approved_messages.csv",
                "text/csv",
                key=f"dl_{i}",
            )


def render(df):
    """Agent UI for the dashboard. df is the dashboard's already-scored table."""
    rows = build_rows(df)
    data_id = json.dumps(rows, default=str)
    if st.session_state.get("agent_data") != data_id:  # new file or class: start a new chat
        for k in [k for k in st.session_state if str(k).startswith(("msg_", "ok_"))]:
            del st.session_state[k]
        st.session_state.agent_data, st.session_state.agent_chat = data_id, []
    chat = st.session_state.agent_chat

    st.subheader("Saarthi Action Agent")
    st.caption(
        f"{len(rows)} students loaded. Names from your file are replaced with codes before "
        "anything is sent to Gemini. Do not type other private details."
    )
    if chat and st.button("New chat"):
        chat.clear()

    examples = [
        "Who needs my help first, and why?",
        "Compare the classes.",
        "Which students have missing data?",
    ]
    picked = None
    for col, example in zip(st.columns(3), examples):
        if col.button(example):
            picked = example
    question = st.chat_input("Ask about your students") or picked

    if question:
        turn = {"q": question, "masked_q": mask(question, rows), "steps": []}
        with st.spinner("Saarthi is checking the data..."):
            try:
                past = [(t["masked_q"], t["masked_a"]) for t in chat[-4:]]
                turn["masked_a"], turn["drafts"] = run_agent(
                    turn["masked_q"], rows, past, turn["steps"]
                )
                for ref in turn["drafts"]:  # fresh drafts start unapproved
                    st.session_state.pop(f"ok_{len(chat)}_{ref}", None)
                    st.session_state.pop(f"msg_{len(chat)}_{ref}", None)
                chat.append(turn)
            except Exception as e:
                st.error("The agent failed.")
                st.code(str(e))

    for i, t in enumerate(chat):
        st.chat_message("user").write(t["q"])
        with st.chat_message("assistant"):
            st.markdown(unmask(t["masked_a"], rows))
            with st.expander("How I got this"):
                for step in t["steps"] or ["No student data was used."]:
                    st.write(unmask(step, rows))
            if t["drafts"]:
                draft_panel(i, t, rows)