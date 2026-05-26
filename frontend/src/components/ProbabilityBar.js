function ProbabilityBar({ label, value }) {
  const safeValue = Math.max(0, Math.min(1, Number(value) || 0));
  const percent = `${(safeValue * 100).toFixed(1)}%`;

  return (
    <div className="probabilityBlock">
      <div className="probabilityHeader">
        <span>{label}</span>
        <strong>{percent}</strong>
      </div>
      <div className="probabilityTrack" aria-label={`${label}: ${percent}`}>
        <span style={{ width: percent }} />
      </div>
    </div>
  );
}

export default ProbabilityBar;
