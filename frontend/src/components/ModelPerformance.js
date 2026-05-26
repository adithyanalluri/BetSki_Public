import { demoPerformanceMetrics } from "../data/demoData";

function ModelPerformance() {
  return (
    <section className="section performanceSection">
      <div className="sectionHeader inlineHeader">
        <div>
          <span className="eyebrow">Model Performance</span>
          <h2>Demo metrics</h2>
        </div>
        <span className="demoTag">Placeholder</span>
      </div>
      <div className="metricGrid">
        {demoPerformanceMetrics.map((metric) => (
          <div className="metricCard" key={metric.label}>
            <span>{metric.label}</span>
            <strong>{metric.value}</strong>
          </div>
        ))}
      </div>
      <p className="mutedCopy">
        These are clearly labeled demo metrics for product presentation. Replace
        them with trained model metrics when you expose a metrics endpoint.
      </p>
    </section>
  );
}

export default ModelPerformance;
