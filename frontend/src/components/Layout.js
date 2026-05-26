import Navbar from "./Navbar";

function Layout({ children }) {
  return (
    <div className="appShell">
      <Navbar />
      <main>{children}</main>
      <footer className="footer">
        <strong>BetSki</strong>
        <span>NBA risk analytics powered by a FastAPI prediction backend.</span>
      </footer>
    </div>
  );
}

export default Layout;
