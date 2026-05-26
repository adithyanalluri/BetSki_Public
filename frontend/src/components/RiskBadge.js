function RiskBadge({ label }) {
  const normalizedLabel = label || "Medium";
  return (
    <span className={`riskBadge risk${normalizedLabel}`}>
      {normalizedLabel}
    </span>
  );
}

export default RiskBadge;
