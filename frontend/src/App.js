import { useEffect, useState } from "react";
import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
  useNavigate,
} from "react-router-dom";
import {
  API_BASE_URL,
  loadDashboardGames,
  loadPastPredictions,
} from "./api/betskiApi";
import Dashboard from "./components/Dashboard";
import LandingPage from "./components/LandingPage";
import Layout from "./components/Layout";
import PastPredictions from "./components/PastPredictions";
import PremiumWaitlistPage from "./components/PremiumWaitlistPage";
import SignInPage from "./components/SignInPage";
import SignUpPage from "./components/SignUpPage";
import { AuthProvider } from "./context/AuthContext";

const initialDashboardState = {
  apiBaseUrl: API_BASE_URL,
  source: "api",
  status: {
    lastUpdated: "",
    rawLastUpdated: "",
    storageSource: "",
    gamesCount: 0,
  },
  games: [],
  error: "",
};

const initialPastPredictionState = {
  apiBaseUrl: API_BASE_URL,
  source: "api",
  status: {
    lastUpdated: "",
    rawLastUpdated: "",
    storageSource: "",
    gamesCount: 0,
  },
  predictions: [],
  error: "",
};

function AppRoutes() {
  const [dashboardState, setDashboardState] = useState(initialDashboardState);
  const [pastPredictionState, setPastPredictionState] = useState(
    initialPastPredictionState,
  );
  const [isLoading, setIsLoading] = useState(true);
  const [pastPredictionsLoading, setPastPredictionsLoading] = useState(true);
  const navigate = useNavigate();

  useEffect(() => {
    let isMounted = true;

    async function loadGames() {
      setIsLoading(true);
      setPastPredictionsLoading(true);
      const [gameData, pastData] = await Promise.all([
        loadDashboardGames(),
        loadPastPredictions(),
      ]);
      if (isMounted) {
        setDashboardState(gameData);
        setPastPredictionState(pastData);
        setIsLoading(false);
        setPastPredictionsLoading(false);
      }
    }

    loadGames();

    return () => {
      isMounted = false;
    };
  }, []);

  return (
    <Layout>
      <Routes>
        <Route
          path="/"
          element={
            <LandingPage
              dashboardState={dashboardState}
              isLoading={isLoading}
              onAnalyzeGames={() => navigate("/games")}
            />
          }
        />
        <Route
          path="/games"
          element={
            <Dashboard dashboardState={dashboardState} isLoading={isLoading} />
          }
        />
        <Route
          path="/past-predictions"
          element={
            <PastPredictions
              pastPredictionState={pastPredictionState}
              isLoading={pastPredictionsLoading}
            />
          }
        />
        <Route path="/signin" element={<SignInPage />} />
        <Route path="/signup" element={<SignUpPage />} />
        <Route path="/premium-waitlist" element={<PremiumWaitlistPage />} />
        <Route
          path="/players"
          element={<Navigate to="/premium-waitlist" replace />}
        />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  );
}

function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
