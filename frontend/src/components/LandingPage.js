function formatProbability(value) {
  const probability = Number(value) || 0;
  const percent = probability > 1 ? probability : probability * 100;
  return `${Math.round(percent)}%`;
}

function LandingPage({ dashboardState, isLoading, onAnalyzeGames }) {
  const latestPrediction =
    dashboardState?.source === "api" ? dashboardState.games?.[0] : null;
  const probability = latestPrediction?.winner_probability || 0;
  const matchup = latestPrediction
    ? `${latestPrediction.away_team} @ ${latestPrediction.home_team}`
    : "";
  const riskLevel =
    latestPrediction?.risk_level || latestPrediction?.risk_label || "";
  const previewContent = (() => {
    if (isLoading) {
      return {
        matchup: "Loading latest prediction...",
        probability: "",
        riskScore: "- / 10",
        riskLevel: "-",
        reason: "Model analysis",
        trackWidth: "0%",
      };
    }

    if (!latestPrediction) {
      return {
        matchup: "No upcoming games available",
        probability: "",
        riskScore: "- / 10",
        riskLevel: "-",
        reason: "Model analysis",
        trackWidth: "0%",
      };
    }

    return {
      matchup,
      probability: formatProbability(probability),
      riskScore: `${latestPrediction.risk_score} / 10`,
      riskLevel,
      reason: latestPrediction.reasons?.[0] || "Model analysis",
      trackWidth: formatProbability(probability),
    };
  })();

  return (
    <section className="hero">
      <div className="heroInner">
        <div className="heroText">
          <span className="eyebrow">NBA betting risk analyzer</span>
          <h1 className="heroLogoText">
            Make Smarter NBA Bets with Data-Driven Risk Scores
          </h1>
          <p className="heroCopy">
            BetSki analyzes upcoming NBA games to give win probabilities, risk
            scores, and clear explanations so you can make informed decisions.
          </p>
          <div className="heroActions">
            <button
              className="primaryButton heroButton"
              type="button"
              onClick={onAnalyzeGames}
            >
              Analyze Games
            </button>
            <span className="trustLine">Used to analyze 1,000+ NBA games</span>
          </div>
        </div>

        <div className="productPreview" aria-label="BetSki product preview">
          <div className="previewTop">
            <span>Live Prediction</span>
            <strong>Upcoming slate</strong>
          </div>
          <div className="previewMatch">
            <span>{previewContent.matchup}</span>
            <strong>{previewContent.probability}</strong>
          </div>
          <div className="previewTrack">
            <span style={{ width: previewContent.trackWidth }} />
          </div>
          <div className="previewStats">
            <div>
              <span>Risk</span>
              <strong>{previewContent.riskScore}</strong>
            </div>
            <div>
              <span>Label</span>
              <strong>{previewContent.riskLevel}</strong>
            </div>
            <div>
              <span>Factor</span>
              <strong>{previewContent.reason}</strong>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

export default LandingPage;
