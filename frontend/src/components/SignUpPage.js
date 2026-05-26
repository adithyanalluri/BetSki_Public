import { useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

function getErrorMessage(error) {
  if (error?.code === "auth/email-already-in-use") {
    return "An account already exists for that email.";
  }

  if (error?.code === "auth/weak-password") {
    return "Use a password with at least 6 characters.";
  }

  if (error?.code === "auth/popup-closed-by-user") {
    return "Google sign-in was closed before it finished.";
  }

  return "Account creation failed. Please try again.";
}

function SignUpPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const { signup, loginWithGoogle } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const destination = location.state?.from?.pathname || "/players";

  async function handleEmailSignup(event) {
    event.preventDefault();
    setError("");
    setIsSubmitting(true);

    try {
      await signup(email, password);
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
        <span className="eyebrow">Join BetSki</span>
        <h1>Create account</h1>
        <p className="authCopy">
          Create a BetSki login to unlock authenticated premium surfaces.
        </p>

        <form className="authForm" onSubmit={handleEmailSignup}>
          <label htmlFor="signup-email">Email</label>
          <input
            id="signup-email"
            autoComplete="email"
            type="email"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            required
          />

          <label htmlFor="signup-password">Password</label>
          <input
            id="signup-password"
            autoComplete="new-password"
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            minLength={6}
            required
          />

          {error ? <div className="authError">{error}</div> : null}

          <button className="primaryButton authSubmit" type="submit" disabled={isSubmitting}>
            {isSubmitting ? "Creating..." : "Create Account"}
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
          Already have an account? <Link to="/signin">Sign in</Link>
        </p>
      </div>
    </section>
  );
}

export default SignUpPage;
