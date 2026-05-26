import GameCard from "./GameCard";

function Dashboard({ dashboardState, isLoading }) {
  const isDemo = dashboardState.source === "demo";
  const lastUpdated = dashboardState.status?.lastUpdated;
  const storageSource = dashboardState.status?.storageSource;

  return (
    <>
      <section className="dashboardHeader">
        <div>
          <span className="eyebrow">Game Dashboard</span>
          <h1>Upcoming NBA Games</h1>
          <p>
            Clean cards for predicted winner, win probability, risk score, risk
            label, and model explanation.
          </p>
        </div>
        <div className="apiStatus">
          <span className={isDemo ? "statusDot demoDot" : "statusDot"} />
          <div>
            <strong>{isDemo ? "Demo mode" : "FastAPI connected"}</strong>
            <span>
              {lastUpdated
                ? `Last updated: ${lastUpdated}`
                : dashboardState.apiBaseUrl}
            </span>
            {!isDemo && storageSource ? (
              <span className="statusMeta">Source: {storageSource}</span>
            ) : null}
          </div>
        </div>
      </section>

      {isDemo ? (
        <div className="notice">
          <strong>Using demo game predictions.</strong>
          <span>
            Live predictions will appear when FastAPI returns data from
            <code> /predictions/latest</code>.
            {dashboardState.error ? ` API detail: ${dashboardState.error}` : ""}
          </span>
        </div>
      ) : null}

      {isLoading ? (
        <div className="gamesGrid">
          <div className="skeletonCard" />
          <div className="skeletonCard" />
          <div className="skeletonCard" />
        </div>
      ) : dashboardState.games.length ? (
        <div className="gamesGrid">
          {dashboardState.games.map((game) => (
            <GameCard game={game} key={game.game_id} />
          ))}
        </div>
      ) : (
        <div className="emptyState">
          <h2>No future games found</h2>
          <p>
            The Games tab only shows matchups dated today or later. Refresh the
            upcoming schedule and future feature pipeline when the next slate is
            ready.
          </p>
        </div>
      )}
    </>
  );
}

export default Dashboard;
