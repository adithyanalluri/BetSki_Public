import { useState } from "react";
import ProbabilityBar from "./ProbabilityBar";
import RiskBadge from "./RiskBadge";

const INITIAL_VISIBLE_PREDICTIONS = 8;

function formatDate(gameDate) {
  const date = new Date(`${gameDate}T12:00:00`);
  if (Number.isNaN(date.getTime())) {
    return gameDate;
  }

  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function scoreLine(prediction) {
  return `${prediction.away_team} ${prediction.away_points}, ${prediction.home_team} ${prediction.home_points}`;
}

function PastPredictionCard({ prediction }) {
  const isHit = prediction.result === "Hit";
  const probabilityLabel =
    prediction.confidence_probability !== null
      ? `${prediction.pick_label} confidence`
      : `${prediction.predicted_winner} pre-game win probability`;
  const probabilityValue =
    prediction.confidence_probability !== null
      ? prediction.confidence_probability
      : prediction.winner_probability;

  return (
    <article className="pastCard">
      <div className="gameMeta">
        <span>{formatDate(prediction.game_date)}</span>
        <span className={isHit ? "resultBadge hitBadge" : "resultBadge missBadge"}>
          {prediction.result}
        </span>
      </div>

      <div className="pastMatchup">
        <div>
          <span>Final</span>
          <strong>{scoreLine(prediction)}</strong>
        </div>
        <RiskBadge label={prediction.risk_label} />
      </div>

      <div className="statRow">
        <div>
          <span>BetSki pick</span>
          <strong>{prediction.pick_label}</strong>
        </div>
        <div>
          <span>Actual winner</span>
          <strong>{prediction.actual_winner}</strong>
        </div>
      </div>

      <ProbabilityBar
        label={probabilityLabel}
        value={probabilityValue}
      />

      <p className="cardSummary">
        {prediction.reasons?.[0] ||
          "Historical prediction explanation is not available."}
      </p>
    </article>
  );
}

function PastPredictions({ pastPredictionState, isLoading }) {
  const [visibleCount, setVisibleCount] = useState(INITIAL_VISIBLE_PREDICTIONS);
  const isDemo = pastPredictionState.source === "demo";
  const predictions = pastPredictionState.predictions || [];
  const visiblePredictions = predictions.slice(0, visibleCount);
  const lastUpdated = pastPredictionState.status?.lastUpdated;
  const storageSource = pastPredictionState.status?.storageSource;
  const statusHits = pastPredictionState.status?.hitCount;
  const statusMisses = pastPredictionState.status?.missCount;
  const hits =
    typeof statusHits === "number"
      ? statusHits
      : predictions.filter((prediction) => prediction.result === "Hit").length;
  const misses =
    typeof statusMisses === "number"
      ? statusMisses
      : predictions.filter((prediction) => prediction.result === "Miss").length;
  const trackedPicks = hits + misses || predictions.length;
  const hitRate =
    typeof pastPredictionState.status?.hitRate === "number"
      ? `${(pastPredictionState.status.hitRate * 100).toFixed(1)}%`
      : trackedPicks
        ? `${Math.round((hits / trackedPicks) * 100)}%`
        : "N/A";
  const hasMore = visibleCount < predictions.length;
  const remainingCount = Math.max(0, predictions.length - visibleCount);
  const nextCount = Math.min(INITIAL_VISIBLE_PREDICTIONS, remainingCount);

  function showMorePredictions() {
    setVisibleCount((currentCount) =>
      Math.min(currentCount + INITIAL_VISIBLE_PREDICTIONS, predictions.length),
    );
  }

  const sourceLabel =
    predictions.length && predictions.some((prediction) => prediction.import_source)
      ? "Historical import"
      : storageSource;

  const statusHeadline = isDemo ? "Demo history" : `${hitRate} hit rate`;
  const historyRange = predictions.length
    ? `${visiblePredictions.length} of ${predictions.length} shown`
    : "N/A";

  return (
    <>
      <section className="dashboardHeader">
        <div>
          <span className="eyebrow">Credibility</span>
          <h1>Past Predictions</h1>
          <p>
            Completed games with BetSki's pre-game pick compared against the
            actual winner. Hits and misses make model performance easy to scan.
          </p>
        </div>
        <div className="apiStatus">
          <span className={isDemo ? "statusDot demoDot" : "statusDot"} />
          <div>
            <strong>{statusHeadline}</strong>
            <span>
              {lastUpdated
                ? `Last updated: ${lastUpdated}`
                : pastPredictionState.apiBaseUrl}
            </span>
            {!isDemo && sourceLabel ? (
              <span className="statusMeta">Source: {sourceLabel}</span>
            ) : null}
          </div>
        </div>
      </section>

      {isDemo ? (
        <div className="notice">
          <strong>Using demo past predictions.</strong>
          <span>
            Real hit/miss results will appear when FastAPI returns
            <code> /predictions/past</code>.
            {pastPredictionState.error ? ` API detail: ${pastPredictionState.error}` : ""}
          </span>
        </div>
      ) : null}

      {isLoading ? (
        <div className="gamesGrid">
          <div className="skeletonCard" />
          <div className="skeletonCard" />
          <div className="skeletonCard" />
        </div>
      ) : predictions.length ? (
        <>
          <div className="credibilityStrip">
            <div>
              <span>Tracked picks</span>
              <strong>{trackedPicks}</strong>
            </div>
            <div>
              <span>Hits</span>
              <strong>{hits}</strong>
            </div>
            <div>
              <span>Misses</span>
              <strong>{misses}</strong>
            </div>
            <div>
              <span>Hit rate</span>
              <strong>{hitRate}</strong>
            </div>
          </div>

          <div className="gamesGrid">
            {visiblePredictions.map((prediction) => (
              <PastPredictionCard
                prediction={prediction}
                key={prediction.game_id}
              />
            ))}
          </div>

          {hasMore ? (
            <div className="showMoreRow">
              <span>{historyRange}</span>
              <button type="button" onClick={showMorePredictions}>
                Show {nextCount} more
              </button>
            </div>
          ) : null}
        </>
      ) : (
        <div className="emptyState">
          <h2>No past predictions yet</h2>
          <p>
            Once completed games are available through the backend, they will
            appear here with hit/miss results.
          </p>
        </div>
      )}
    </>
  );
}

export default PastPredictions;
