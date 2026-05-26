import { Link, NavLink } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function Navbar() {
  const { currentUser, loading, logout } = useAuth();
  const accountEmail = currentUser?.email || "Signed in";
  const accountInitial = accountEmail.trim().charAt(0).toUpperCase() || "A";

  async function handleLogout() {
    await logout();
  }

  return (
    <header className="navbar">
      <Link
        className="brand"
        to="/"
        aria-label="Go to BetSki home"
      >
        <span className="brandMark">B</span>
        <span>BetSki</span>
      </Link>

      <nav className="navLinks" aria-label="Primary navigation">
        <NavLink
          className={({ isActive }) =>
            isActive ? "navLink active" : "navLink"
          }
          to="/"
          end
        >
          Overview
        </NavLink>
        <NavLink
          className={({ isActive }) =>
            isActive ? "navLink active" : "navLink"
          }
          to="/games"
        >
          Games
        </NavLink>
        <NavLink
          className={({ isActive }) =>
            isActive ? "navLink active" : "navLink"
          }
          to="/past-predictions"
        >
          Past Predictions
        </NavLink>
        <NavLink
          className={({ isActive }) =>
            isActive ? "navLink active premiumNav" : "navLink premiumNav"
          }
          to="/premium-waitlist"
        >
          Players
        </NavLink>
        <Link
          className="primaryButton navCta"
          to="/games"
        >
          Analyze Games
        </Link>
        {currentUser ? (
          <div className="navAuth">
            <details className="accountMenu">
              <summary
                className="accountTrigger"
                aria-label="Open account menu"
              >
                <span className="accountAvatar" aria-hidden="true">
                  {accountInitial}
                </span>
                <span className="accountLabel">Account</span>
              </summary>
              <div className="accountDropdown">
                <span className="accountEmail">{accountEmail}</span>
                <button
                  className="secondaryButton navAuthButton accountSignOut"
                  type="button"
                  onClick={handleLogout}
                >
                  Sign Out
                </button>
              </div>
            </details>
          </div>
        ) : (
          <Link
            className="secondaryButton navAuthButton"
            to="/signin"
            aria-disabled={loading ? "true" : undefined}
          >
            Sign In
          </Link>
        )}
      </nav>
    </header>
  );
}

export default Navbar;
