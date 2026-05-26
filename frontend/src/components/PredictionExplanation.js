function PredictionExplanation({ reasons }) {
  return (
    <div className="predictionExplanation">
      <h4>Key factors</h4>
      <ul>
        {reasons.map((reason) => (
          <li key={reason}>{reason}</li>
        ))}
      </ul>
      <p className="disclaimer">
        This tool is for educational and analytical purposes only. It does not
        guarantee betting outcomes.
      </p>
    </div>
  );
}

export default PredictionExplanation;
