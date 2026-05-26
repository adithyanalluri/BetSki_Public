import { useState } from "react";
import PredictionExplanation from "./PredictionExplanation";
import ProbabilityBar from "./ProbabilityBar";
import RiskBadge from "./RiskBadge";

function formatDate(gameDate, status) {
  const date = new Date(`${gameDate}T12:00:00`);
  const formattedDate = Number.isNaN(date.getTime())
    ? gameDate
    : date.toLocaleDateString("en-US", {
        month: "short",
        day: "numeric",
        year: "numeric",
      });

  return status ? `${formattedDate} at ${status}` : formattedDate;
}

function hasValue(value) {
  return value !== null && value !== undefined && value !== "";
}

function formatAmericanOdds(value) {
  if (!hasValue(value)) {
    return "N/A";
  }

  const odds = Number(value);
  if (!Number.isFinite(odds)) {
    return "N/A";
  }

  return odds > 0 ? `+${odds}` : String(odds);
}

function formatPercent(value) {
  if (!hasValue(value)) {
    return "N/A";
  }

  const percent = Number(value);
  if (!Number.isFinite(percent)) {
    return "N/A";
  }

  return `${(percent * 100).toFixed(1)}%`;
}

function GameCard({ game }) {
  const [isExpanded, setIsExpanded] = useState(false);
  const probability = game.winner_probability || 0;
  const oddsAvailable = game.odds_available === true;

  return (
    <article className="gameCard">
      <div className="gameMeta">
        <span>{formatDate(game.game_date, game.status)}</span>
        <RiskBadge label={game.risk_label} />
      </div>

      <div className="matchup">
        <div>
          <span>Away</span>
          <strong>{game.away_team}</strong>
        </div>
        <b>@</b>
        <div>
          <span>Home</span>
          <strong>{game.home_team}</strong>
        </div>
      </div>

      <div className="statRow">
        <div>
          <span>Predicted winner</span>
          <strong>{game.predicted_winner}</strong>
        </div>
        <div>
          <span>Risk score</span>
          <strong>{game.risk_score} / 10</strong>
        </div>
      </div>

      <ProbabilityBar
        label={`${game.predicted_winner} win probability`}
        value={probability}
      />

      {oddsAvailable ? (
        <section className="marketComparison" aria-label="Market Comparison">
          <h4>Market Comparison</h4>
          <div className="marketGrid">
            <div>
              <span>Sportsbook</span>
              <strong>{game.sportsbook}</strong>
            </div>
            <div>
              <span>Odds</span>
              <strong>
                {game.home_team}: {formatAmericanOdds(game.home_odds)}
                <br />
                {game.away_team}: {formatAmericanOdds(game.away_odds)}
              </strong>
            </div>
            <div>
              <span>Market probability</span>
              <strong>
                {game.home_team}: {formatPercent(game.market_home_probability)}
                <br />
                {game.away_team}: {formatPercent(game.market_away_probability)}
              </strong>
            </div>
            <div>
              <span>Adjusted market probability</span>
              <strong>
                {game.home_team}:{" "}
                {formatPercent(game.market_adjusted_home_probability)}
                <br />
                {game.away_team}:{" "}
                {formatPercent(game.market_adjusted_away_probability)}
              </strong>
            </div>
            <div>
              <span>Value side</span>
              <strong>{game.value_side || "N/A"}</strong>
            </div>
            <div>
              <span>Value rating</span>
              <strong>{game.value_rating || "N/A"}</strong>
            </div>
          </div>
          <p>Model-vs-market comparison. Not financial advice.</p>
        </section>
      ) : (
        <p className="oddsUnavailable">Odds not available yet</p>
      )}

      <p className="cardSummary">
        {game.reasons?.[0] || "Prediction explanation is not available for this game."}
      </p>

      <button
        className="secondaryButton fullWidth"
        type="button"
        onClick={() => setIsExpanded((current) => !current)}
      >
        {isExpanded ? "Hide details" : "View details"}
      </button>

      {isExpanded ? (
        <div className="expandedCard">
          <div className="detailGrid">
            <div>
              <span>Team matchup</span>
              <strong>
                {game.away_team} at {game.home_team}
              </strong>
            </div>
            <div>
              <span>Model prediction</span>
              <strong>{game.predicted_winner}</strong>
            </div>
            <div>
              <span>Confidence</span>
              <strong>{(probability * 100).toFixed(1)}%</strong>
            </div>
            <div>
              <span>Risk profile</span>
              <strong>
                {game.risk_score} / 10, {game.risk_label}
              </strong>
            </div>
          </div>
          <PredictionExplanation reasons={game.reasons || []} />
        </div>
      ) : null}
    </article>
  );
}

export default GameCard;
