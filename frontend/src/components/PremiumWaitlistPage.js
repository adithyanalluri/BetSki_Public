import { useEffect, useState } from "react";
import { useAuth } from "../context/AuthContext";

const WAITLIST_STORAGE_KEY = "betski_premium_waitlist";

function normalizeEmail(email) {
  return email.trim().toLowerCase();
}

function isValidEmail(email) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
}

function loadWaitlistEntries() {
  try {
    const storedEntries = window.localStorage.getItem(WAITLIST_STORAGE_KEY);
    const parsedEntries = storedEntries ? JSON.parse(storedEntries) : [];
    return Array.isArray(parsedEntries) ? parsedEntries : [];
  } catch (error) {
    return [];
  }
}

function PremiumWaitlistPage() {
  const { currentUser } = useAuth();
  const [email, setEmail] = useState(currentUser?.email || "");
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [success, setSuccess] = useState(false);

  useEffect(() => {
    if (currentUser?.email) {
      setEmail(currentUser.email);
    }
  }, [currentUser]);

  function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setSuccess(false);

    const normalizedEmail = normalizeEmail(email);

    if (!isValidEmail(normalizedEmail)) {
      setError("Enter a valid email to join the waitlist.");
      return;
    }

    const entries = loadWaitlistEntries();
    const hasAlreadyJoined = entries.some(
      (entry) => normalizeEmail(entry.email || "") === normalizedEmail,
    );

    if (hasAlreadyJoined) {
      setError("This email is already on the premium waitlist.");
      return;
    }

    const nextEntries = [
      ...entries,
      {
        email: normalizedEmail,
        name: name.trim(),
        joinedAt: new Date().toISOString(),
      },
    ];

    window.localStorage.setItem(
      WAITLIST_STORAGE_KEY,
      JSON.stringify(nextEntries),
    );
    setSuccess(true);
  }

  return (
    <section className="premiumPage premiumWaitlistPage">
      <div className="premiumPanel premiumWaitlistPanel">
        <div className="waitlistIntro">
          <span className="eyebrow">BetSki Premium</span>
          <h1>Join the BetSki Premium Waitlist</h1>
          <p className="tagline">
            Player props, advanced odds tools, bankroll insights, and premium
            risk analytics are coming soon.
          </p>
          <p className="heroCopy">
            Get first access when BetSki opens premium tools built for sharper
            player-level analysis and more disciplined betting decisions.
          </p>
        </div>

        <div className="waitlistGrid">
          <form className="authForm waitlistForm" onSubmit={handleSubmit}>
            <label htmlFor="waitlist-email">Email</label>
            <input
              id="waitlist-email"
              autoComplete="email"
              type="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              required
            />

            <label htmlFor="waitlist-name">Name optional</label>
            <input
              id="waitlist-name"
              autoComplete="name"
              type="text"
              value={name}
              onChange={(event) => setName(event.target.value)}
            />

            {error ? <div className="authError">{error}</div> : null}
            {success ? (
              <div className="waitlistSuccess">You're on the waitlist.</div>
            ) : null}

            <button className="primaryButton authSubmit" type="submit">
              Join Waitlist
            </button>
          </form>

          <div className="waitlistPreview" aria-label="Premium features preview">
            <span>Coming soon</span>
            <strong>Premium betting intelligence</strong>
            <p>Player prop projections</p>
            <p>Advanced odds movement tools</p>
            <p>Bankroll insight snapshots</p>
            <p>Risk analytics for premium decisions</p>
          </div>
        </div>
      </div>
    </section>
  );
}

export default PremiumWaitlistPage;
