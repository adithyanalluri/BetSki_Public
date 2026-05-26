from __future__ import annotations

from typing import Any

import requests
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"
PREDICT_URL = f"{API_BASE_URL}/predict"
UPCOMING_URL = f"{API_BASE_URL}/upcoming"
PREDICT_FUTURE_URL = f"{API_BASE_URL}/predict-future"
REQUEST_TIMEOUT_SECONDS = 10
REQUIRED_PREDICTION_FIELDS = {
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "home_win_probability",
    "away_win_probability",
    "predicted_winner",
    "risk_score",
    "risk_level",
    "reasons",
}
REQUIRED_UPCOMING_FIELDS = {
    "game_id",
    "game_date",
    "home_team",
    "away_team",
}


def format_probability(probability: float) -> str:
    return f"{probability:.1%}"


def get_error_detail(response: requests.Response, fallback: str) -> str:
    try:
        payload = response.json()
    except ValueError:
        return fallback

    if not isinstance(payload, dict):
        return fallback

    detail = payload.get("detail")
    return str(detail) if detail else fallback


def validate_prediction_response(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected API response. Expected a prediction object.")

    missing_fields = REQUIRED_PREDICTION_FIELDS.difference(result)
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise RuntimeError(f"Unexpected API response. Missing fields: {missing}")

    if not isinstance(result["reasons"], list):
        raise RuntimeError("Unexpected API response. Reasons must be a list.")

    return result


def validate_upcoming_response(result: Any) -> list[dict[str, Any]]:
    if not isinstance(result, list):
        raise RuntimeError("Unexpected API response. Expected a list of upcoming games.")

    upcoming_games = []
    for game in result:
        if not isinstance(game, dict):
            raise RuntimeError("Unexpected API response. Upcoming game must be an object.")

        missing_fields = REQUIRED_UPCOMING_FIELDS.difference(game)
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise RuntimeError(
                f"Unexpected API response. Upcoming game missing fields: {missing}"
            )

        upcoming_games.append(game)

    return upcoming_games


def fetch_prediction(game_id: str, url: str) -> dict[str, Any]:
    response = requests.post(
        url,
        json={"game_id": game_id},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    if response.status_code == 404:
        detail = get_error_detail(response, "Game ID was not found.")
        raise ValueError(detail)

    if response.status_code >= 400:
        detail = get_error_detail(response, "Prediction request failed.")
        raise RuntimeError(detail)

    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("Unexpected API response. Expected JSON.") from exc

    return validate_prediction_response(result)


def fetch_upcoming_games() -> list[dict[str, Any]]:
    response = requests.get(
        UPCOMING_URL,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    if response.status_code >= 400:
        detail = get_error_detail(response, "Upcoming games request failed.")
        raise RuntimeError(detail)

    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("Unexpected API response. Expected JSON.") from exc

    return validate_upcoming_response(result)


def handle_api_error(exc: Exception) -> None:
    if isinstance(exc, requests.exceptions.ConnectionError):
        st.error("FastAPI backend is not running. Start it on port 8000 first.")
    elif isinstance(exc, requests.exceptions.Timeout):
        st.error("FastAPI backend did not respond in time. Try again.")
    elif isinstance(exc, requests.exceptions.RequestException):
        st.error("Could not reach the FastAPI backend.")
    else:
        st.error(str(exc))

    st.stop()


def format_matchup(result: dict[str, Any]) -> str:
    return f"{result['away_team']} @ {result['home_team']}"


def format_upcoming_option(game: dict[str, Any]) -> str:
    return (
        f"{game['game_date']} | {game['away_team']} @ {game['home_team']} | "
        f"{game['game_id']}"
    )


def render_prediction(result: dict[str, Any]) -> None:
    st.success("Matchup analyzed successfully.")
    st.divider()

    st.header(format_matchup(result))
    st.caption(f"Game date: {result['game_date']}")

    winner_column, risk_column = st.columns(2)
    winner_column.metric(
        "Predicted Winner",
        result["predicted_winner"],
    )
    risk_column.metric(
        "Risk Score",
        f"{result['risk_score']} / 10",
    )

    st.write("")
    probability_columns = st.columns(2)
    probability_columns[0].metric(
        "Home Win Probability",
        format_probability(result["home_win_probability"]),
    )
    probability_columns[1].metric(
        "Away Win Probability",
        format_probability(result["away_win_probability"]),
    )

    st.metric("Risk Level", result["risk_level"])

    st.subheader("Why this prediction?")
    for reason in result["reasons"]:
        st.markdown(f"- {reason}")


def render_historical_prediction_tab() -> None:
    st.write("Analyze a completed matchup by historical Game ID.")

    game_id = st.text_input(
        "Historical Game ID",
        placeholder="Example: 0022300076",
    ).strip()

    if st.button("Analyze Historical Matchup", type="primary"):
        if not game_id:
            st.warning("Enter a Game ID before analyzing a matchup.")
            st.stop()

        try:
            with st.spinner("Analyzing historical matchup..."):
                result = fetch_prediction(game_id, PREDICT_URL)
        except (requests.exceptions.RequestException, ValueError, RuntimeError) as exc:
            handle_api_error(exc)

        render_prediction(result)


def render_future_prediction_tab() -> None:
    st.write("Choose an upcoming game and analyze betting risk before tipoff.")

    try:
        with st.spinner("Loading upcoming games..."):
            upcoming_games = fetch_upcoming_games()
    except (requests.exceptions.RequestException, RuntimeError) as exc:
        handle_api_error(exc)

    if not upcoming_games:
        st.warning("No upcoming games found.")
        return

    selected_game = st.selectbox(
        "Upcoming Game",
        options=upcoming_games,
        format_func=format_upcoming_option,
    )

    if st.button("Analyze Future Matchup", type="primary"):
        if not selected_game or "game_id" not in selected_game:
            st.error("Select a valid upcoming game before analyzing.")
            st.stop()

        try:
            with st.spinner("Analyzing future matchup..."):
                result = fetch_prediction(
                    str(selected_game["game_id"]),
                    PREDICT_FUTURE_URL,
                )
        except (requests.exceptions.RequestException, ValueError, RuntimeError) as exc:
            handle_api_error(exc)

        render_prediction(result)


def main() -> None:
    st.set_page_config(page_title="BetSki", layout="centered")

    st.title("BetSki")
    st.subheader("NBA Betting Risk Analyzer")
    st.write("")
    st.info("Start the FastAPI backend before analyzing a matchup.")

    mode = st.radio(
        "Prediction Mode",
        ["Historical Prediction", "Future Prediction"],
        horizontal=True,
    )

    st.write("")

    if mode == "Historical Prediction":
        render_historical_prediction_tab()
    else:
        render_future_prediction_tab()


if __name__ == "__main__":
    main()
