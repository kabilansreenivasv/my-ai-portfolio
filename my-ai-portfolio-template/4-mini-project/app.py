import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
REQUIRED_COLUMNS = {"department", "overtime", "job_satisfaction", "attrition"}
MIN_GROUP_SIZE_FOR_RISK = 5

load_dotenv(ROOT / ".env")


class GroqAPIError(Exception):
    pass


def prepare_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    if raw.empty:
        return None, ["The CSV has a header but contains no data rows."]

    missing_columns = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing_columns:
        missing = ", ".join(missing_columns)
        return None, [f"Missing required column(s): {missing}."]

    frame = raw.copy()
    errors = []

    frame["department"] = frame["department"].astype("string").str.strip()
    if frame["department"].isna().any() or frame["department"].eq("").any():
        errors.append("The department column contains blank values.")

    for column in ("overtime", "attrition"):
        normalized = frame[column].astype("string").str.strip().str.casefold()
        invalid = normalized.isna() | ~normalized.isin({"yes", "no"})
        if invalid.any():
            errors.append(f"The {column} column must contain only Yes or No values.")
        else:
            frame[column] = normalized.map({"yes": "Yes", "no": "No"})

    satisfaction = pd.to_numeric(frame["job_satisfaction"], errors="coerce")
    invalid_satisfaction = (
        satisfaction.isna()
        | ~satisfaction.between(1, 5)
        | satisfaction.mod(1).ne(0)
    )
    if invalid_satisfaction.any():
        errors.append("The job_satisfaction column must contain whole-number levels from 1 to 5.")
    else:
        frame["job_satisfaction"] = satisfaction.astype(int)

    if errors:
        return None, errors
    return frame, []


def summarize_dimension(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    summary = (
        frame.groupby(column, as_index=False, dropna=False)
        .agg(
            sample_size=("attrition", "size"),
            attrition_count=("attrition", lambda values: values.eq("Yes").sum()),
        )
    )
    summary["attrition_rate_pct"] = (
        summary["attrition_count"] / summary["sample_size"] * 100
    ).round(1)
    return summary.sort_values(
        ["attrition_rate_pct", "sample_size", column],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def summarize_dataset(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    attrition_count = int(frame["attrition"].eq("Yes").sum())
    total_employees = int(frame.shape[0])
    metrics = {
        "total_employees": total_employees,
        "attrition_count": attrition_count,
        "overall_attrition_rate_pct": round(attrition_count / total_employees * 100, 1),
    }
    tables = {
        "department": summarize_dimension(frame, "department"),
        "overtime": summarize_dimension(frame, "overtime"),
        "job_satisfaction": summarize_dimension(frame, "job_satisfaction"),
    }
    return metrics, tables


def build_risk_candidates(tables: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    candidates = []
    for dimension, table in tables.items():
        eligible = table.loc[table["sample_size"] >= MIN_GROUP_SIZE_FOR_RISK]
        if eligible.empty:
            raise ValueError(
                f"No {dimension.replace('_', ' ')} group has at least "
                f"{MIN_GROUP_SIZE_FOR_RISK} records after filtering."
            )
        top = eligible.iloc[0]
        segment_value = top[dimension]
        if dimension == "job_satisfaction":
            segment_value = int(segment_value)
        segment = str(segment_value)
        candidates.append(
            {
                "candidate_id": f"{dimension}:{segment}",
                "dimension": dimension,
                "segment": segment,
                "sample_size": int(top["sample_size"]),
                "attrition_count": int(top["attrition_count"]),
                "attrition_rate_pct": float(top["attrition_rate_pct"]),
            }
        )
    return candidates


def parse_risk_factors(content: str, candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("The model response was not valid JSON.") from exc

    factors = parsed.get("risk_factors") if isinstance(parsed, dict) else None
    expected_ids = {candidate["candidate_id"] for candidate in candidates}
    if not isinstance(factors, list) or len(factors) != len(expected_ids):
        raise ValueError("Expected exactly three risk factors in the AI response.")

    validated = []
    seen_ids = set()
    for factor in factors:
        if not isinstance(factor, dict):
            raise ValueError("Each risk factor must be a JSON object.")
        candidate_id = factor.get("candidate_id")
        reason = factor.get("reason")
        if (
            not isinstance(candidate_id, str)
            or candidate_id not in expected_ids
            or candidate_id in seen_ids
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("Risk factors must reference each supplied candidate once and include a reason.")
        seen_ids.add(candidate_id)
        validated.append({"candidate_id": candidate_id, "reason": reason.strip()})

    if seen_ids != expected_ids:
        raise ValueError("The AI response did not cover all computed risk factors.")
    return validated


def parse_retention_actions(content: str) -> list[dict[str, str]]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("The model response was not valid JSON.") from exc

    actions = parsed.get("actions") if isinstance(parsed, dict) else None
    required_fields = {"action", "target_group", "reason"}
    if not isinstance(actions, list) or len(actions) != 3:
        raise ValueError("Expected exactly three retention actions.")

    validated = []
    for action in actions:
        if (
            not isinstance(action, dict)
            or set(action) != required_fields
            or any(not isinstance(action[field], str) or not action[field].strip() for field in required_fields)
        ):
            raise ValueError("Each action must include non-empty action, target_group, and reason fields.")
        validated.append({field: action[field].strip() for field in ("action", "target_group", "reason")})
    return validated


def get_groq_api_key() -> str:
    try:
        secret_key = st.secrets["GROQ_API_KEY"]
    except (FileNotFoundError, KeyError):
        secret_key = None
    return str(secret_key or os.getenv("GROQ_API_KEY", "")).strip()


def load_prompt(filename: str) -> str:
    return (ROOT / "prompts" / filename).read_text(encoding="utf-8")


def call_groq(prompt: str, api_key: str, *, json_mode: bool = False) -> str:
    body: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an HR analytics assistant. Use only the supplied aggregate data. "
                    "Do not infer causes, invent figures, or make individual employment decisions."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 900,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    try:
        response = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=body,
            timeout=45,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status:
            raise GroqAPIError(f"Groq API request failed with HTTP {status}.") from exc
        raise GroqAPIError("Could not reach the Groq API. Check the connection and try again.") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise GroqAPIError("Groq returned a response that was not valid JSON.") from exc

    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise GroqAPIError("Groq returned no completion. Try again.")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise GroqAPIError("Groq returned an empty completion. Try again.")
    return content.strip()


def main() -> None:
    st.set_page_config(page_title="Employee Attrition Insights", layout="wide")
    st.title("Employee Attrition Insights")
    st.caption("Explore aggregate attrition patterns and generate a leadership briefing.")

    uploaded_file = st.file_uploader("Upload an employee attrition CSV", type=["csv"])
    try:
        if uploaded_file is not None:
            raw = pd.read_csv(BytesIO(uploaded_file.getvalue()))
        else:
            raw = pd.read_csv(ROOT / "data" / "employee_attrition.csv")
            st.caption("Showing the bundled sample dataset. Upload a CSV to replace it.")
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.error(f"Could not read the CSV: {exc}")
        return

    st.subheader("CSV preview")
    st.dataframe(raw.head(10), use_container_width=True)
    frame, validation_errors = prepare_dataset(raw)
    if validation_errors:
        for error in validation_errors:
            st.error(error)
        return
    if frame is None:
        st.error("The CSV could not be validated.")
        return

    st.sidebar.header("Filters")
    departments = sorted(frame["department"].unique().tolist())
    overtime_values = sorted(frame["overtime"].unique().tolist())
    satisfaction_values = sorted(frame["job_satisfaction"].unique().tolist())
    selected_departments = st.sidebar.multiselect("Department", departments, default=departments)
    selected_overtime = st.sidebar.multiselect("Overtime", overtime_values, default=overtime_values)
    selected_satisfaction = st.sidebar.multiselect(
        "Job satisfaction level", satisfaction_values, default=satisfaction_values
    )

    filtered = frame.loc[
        frame["department"].isin(selected_departments)
        & frame["overtime"].isin(selected_overtime)
        & frame["job_satisfaction"].isin(selected_satisfaction)
    ].copy()
    if filtered.empty:
        st.warning("No records match the selected filters. Adjust the filters to continue.")
        return

    metrics, tables = summarize_dataset(filtered)
    st.subheader("Attrition overview")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Employees in view", f"{metrics['total_employees']:,}")
    metric_columns[1].metric("Attrition cases", f"{metrics['attrition_count']:,}")
    metric_columns[2].metric("Overall attrition rate", f"{metrics['overall_attrition_rate_pct']:.1f}%")

    st.subheader("Attrition rate by department")
    st.bar_chart(tables["department"], x="department", y="attrition_rate_pct")
    st.subheader("Attrition rate by overtime")
    st.bar_chart(tables["overtime"], x="overtime", y="attrition_rate_pct")
    with st.expander("Attrition by satisfaction level"):
        st.bar_chart(tables["job_satisfaction"], x="job_satisfaction", y="attrition_rate_pct")

    with st.expander("Pandas-computed summary tables"):
        st.write("Department")
        st.dataframe(tables["department"], use_container_width=True, hide_index=True)
        st.write("Overtime")
        st.dataframe(tables["overtime"], use_container_width=True, hide_index=True)
        st.write("Job satisfaction")
        st.dataframe(tables["job_satisfaction"], use_container_width=True, hide_index=True)

    try:
        risk_candidates = build_risk_candidates(tables)
    except ValueError as exc:
        risk_candidates = []
        risk_candidate_error = str(exc)
    else:
        risk_candidate_error = ""

    briefing_input = {
        "metrics": metrics,
        "department": tables["department"].to_dict(orient="records"),
        "overtime": tables["overtime"].to_dict(orient="records"),
        "job_satisfaction": tables["job_satisfaction"].to_dict(orient="records"),
    }
    fingerprint = hashlib.sha256(
        json.dumps(briefing_input, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if st.button("Generate AI briefing and recommendations", type="primary"):
        api_key = get_groq_api_key()
        if not api_key:
            st.error("GROQ_API_KEY is missing. Add it to Streamlit Secrets or a local .env file.")
        elif risk_candidate_error:
            st.error(f"AI analysis is unavailable: {risk_candidate_error}")
        else:
            results: dict[str, Any] = {"briefing": None, "risks": None, "actions": None, "errors": {}}
            briefing_prompt = load_prompt("leadership_briefing.txt").replace(
                "{{SUMMARY_JSON}}", json.dumps(briefing_input, ensure_ascii=False)
            )
            risk_prompt = load_prompt("risk_factors.txt").replace(
                "{{RISK_CANDIDATES_JSON}}", json.dumps(risk_candidates, ensure_ascii=False)
            )
            actions_input = {"metrics": metrics, "risk_factors": risk_candidates}
            actions_prompt = load_prompt("retention_actions.txt").replace(
                "{{ACTION_CONTEXT_JSON}}", json.dumps(actions_input, ensure_ascii=False)
            )

            try:
                briefing = call_groq(briefing_prompt, api_key)
                if len(briefing.split()) > 200:
                    raise ValueError("The briefing exceeded the 200-word limit.")
                results["briefing"] = briefing
            except (GroqAPIError, ValueError, OSError) as exc:
                results["errors"]["briefing"] = str(exc)

            try:
                risk_content = call_groq(risk_prompt, api_key, json_mode=True)
                results["risks"] = parse_risk_factors(risk_content, risk_candidates)
            except (GroqAPIError, ValueError, OSError) as exc:
                results["errors"]["risks"] = str(exc)

            try:
                action_content = call_groq(actions_prompt, api_key, json_mode=True)
                results["actions"] = parse_retention_actions(action_content)
            except (GroqAPIError, ValueError, OSError) as exc:
                results["errors"]["actions"] = str(exc)

            st.session_state["ai_results"] = {"fingerprint": fingerprint, "results": results}

    stored = st.session_state.get("ai_results")
    if not stored or stored.get("fingerprint") != fingerprint:
        return

    results = stored["results"]
    st.subheader("AI-generated leadership briefing")
    if results["briefing"]:
        st.write(results["briefing"])
        st.download_button(
            "Download briefing",
            data=results["briefing"],
            file_name="leadership_briefing.txt",
            mime="text/plain",
        )
    else:
        st.error(f"Briefing unavailable: {results['errors'].get('briefing', 'No briefing was returned.')}")

    st.subheader("Top risk factors")
    if results["risks"]:
        risk_by_id = {candidate["candidate_id"]: candidate for candidate in risk_candidates}
        for factor in results["risks"]:
            candidate = risk_by_id[factor["candidate_id"]]
            dimension_label = candidate["dimension"].replace("_", " ").title()
            st.markdown(
                f"**{dimension_label}: {candidate['segment']}** - "
                f"{candidate['attrition_rate_pct']:.1f}% attrition "
                f"({candidate['attrition_count']} of {candidate['sample_size']} employees). "
                f"{factor['reason']}"
            )
    else:
        st.error(f"Risk factors unavailable: {results['errors'].get('risks', 'No risk factors were returned.')}")

    st.subheader("Retention actions")
    if results["actions"]:
        st.json({"actions": results["actions"]})
    else:
        st.error(f"Retention actions unavailable: {results['errors'].get('actions', 'No actions were returned.')}")


if __name__ == "__main__":
    main()
