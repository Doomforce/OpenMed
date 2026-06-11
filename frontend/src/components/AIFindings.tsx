type Finding = {
  finding: string;
  logit_score: number;
};

type Props = {
  findings: Finding[];
  modelName?: string;
};

export default function AIFindings({ findings, modelName }: Props) {
  if (!findings || findings.length === 0) {
    return null;
  }

  const isMura =
    modelName?.toLowerCase().includes("mura") ||
    findings.some((item) => item.finding.includes("(MURA)"));

  if (isMura) {
    const abnormal = findings.find(
      (item) => item.finding === "Abnormal (MURA)"
    );

    const abnormalLogit = abnormal?.logit_score ?? 0;
    const abnormalProb = 1 / (1 + Math.exp(-abnormalLogit));
    const normalProb = 1 - abnormalProb;

    return (
      <div className="ai-findings-container">
        <h2>MURA Normality Confidence</h2>

        <div className="finding-row">
          <div className="finding-header">
            <span className="finding-name">
              Abnormal
            </span>
            <span className="finding-logit">
              Confidence: {(abnormalProb * 100).toFixed(1)}%
            </span>
          </div>

          <div className="bar-wrapper">
            <div
              className="bar-fill"
              style={{ width: `${abnormalProb * 100}%` }}
            />
          </div>
        </div>

        <div className="finding-row">
          <div className="finding-header">
            <span className="finding-name">
              Normal
            </span>
            <span className="finding-logit">
              Confidence: {(normalProb * 100).toFixed(1)}%
            </span>
          </div>

          <div className="bar-wrapper">
            <div
              className="bar-fill"
              style={{ width: `${normalProb * 100}%` }}
            />
          </div>
        </div>
      </div>
    );
  }

  const max = Math.max(...findings.map(f => f.logit_score));
  const min = Math.min(...findings.map(f => f.logit_score));

  const normalize = (value: number) => {
    if (max === min) return 0.5;
    return (value - min) / (max - min);
  };

  return (
    <div className="ai-findings-container">
      <h2>AI Imaging Signals</h2>

      {findings.map((item, index) => {
        const activation = normalize(item.logit_score);

        return (
          <div key={index} className="finding-row">

            <div className="finding-header">
              <span className="finding-name">
                {item.finding}
              </span>

              <span className="finding-logit">
                Logit: {item.logit_score.toFixed(4)}
              </span>
            </div>

            <div className="bar-wrapper">
              <div
                className="bar-fill"
                style={{ width: `${activation * 100}%` }}
              />
            </div>

          </div>
        );
      })}
    </div>
  );
}