import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function getErrorMessage(error) {
  if (error?.code === "auth/invalid-credential") {
    return "The email or password is incorrect.";
  }

  if (error?.code === "auth/popup-closed-by-user") {
    return "Google sign-in was closed before it finished.";
  }

  return "Sign in failed. Please try again.";
}

function SignInPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const { login, loginWithGoogle } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const destination = location.state?.from?.pathname || "/players";

  async function handleEmailSignIn(event) {
    event.preventDefault();
    setError("");
    setIsSubmitting(true);

    try {
      await login(email, password);
      navigate(destination, { replace: true });
    } catch (authError) {
      setError(getErrorMessage(authError));
    } finally {
      setIsSubmitting(false);
    }
  }

  async function handleGoogleSignIn() {
    setError("");
    setIsSubmitting(true);

    try {
      await loginWithGoogle();
      navigate(destination, { replace: true });
    } catch (authError) {
      setError(getErrorMessage(authError));
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <section className="authPage">
      <div className="authPanel">
        <span className="eyebrow">BetSki account</span>
        <h1>Sign in</h1>
        <p className="authCopy">
          Access premium player prediction tools with your BetSki account.
        </p>

        <form className="authForm" onSubmit={handleEmailSignIn}>
          <label htmlFor="signin-email">Email</label>
          <input
            id="signin-email"
            autoComplete="email"
            type="email"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            required
          />

          <label htmlFor="signin-password">Password</label>
          <input
            id="signin-password"
            autoComplete="current-password"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            required
          />

          {error ? <div className="authError">{error}</div> : null}

          <button className="primaryButton authSubmit" type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Signing in..." : "Sign In"}
          </button>
        </form>

        <button
          className="secondaryButton googleButton"
          type="button"
          onClick={handleGoogleSignIn}
          disabled={isSubmitting}
        >
          Continue with Google
        </button>

        <p className="authSwitch">
          New to BetSki? <Link to="/signup">Create an account</Link>
        </p>
      </div>
    </section>
  );
}

export default SignInPage;
