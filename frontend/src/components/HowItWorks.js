const steps = [
  "Collect NBA data",
  "Generate pre-game features",
  "Predict win probability",
  "Convert uncertainty into risk score",
  "Explain prediction",
];

function HowItWorks() {
  return (
    <section className="section">
      <div className="sectionHeader">
        <span className="eyebrow">Workflow</span>
        <h2>How it works</h2>
      </div>
      <div className="workflowGrid">
        {steps.map((step, index) => (
          <div className="workflowCard" key={step}>
            <span>{index + 1}</span>
            <strong>{step}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

export default HowItWorks;
