import AIFindings from "./AIFindings";

type Props = {
  isOpen: boolean;
  onClose: () => void;
  patient: {
    name: string;
    age: string;
    gender: string;
    bodyPart: string;
  };
  modelName?: string;
  findings: any[];
  interpretation?: string;
};

export default function ResultsModal({
  isOpen,
  onClose,
  patient,
  modelName,
  findings,
  interpretation,
}: Props) {
  if (!isOpen) return null;

  return (
    <div className="modal-overlay">
      <div className="modal-content">

        <div className="modal-header">
          <h2>Clinical Analysis Report</h2>
          <button className="close-btn" onClick={onClose}>
            ×
          </button>
        </div>

        <div className="patient-summary">
          <p><strong>Name:</strong> {patient.name}</p>
          <p><strong>Age:</strong> {patient.age}</p>
          <p><strong>Gender:</strong> {patient.gender}</p>
          <p><strong>Body Part:</strong> {patient.bodyPart}</p>
        </div>

        <AIFindings
          findings={findings}
          modelName={modelName}
        />

        <div className="interpretation-section">
          <h3>AI Interpretation</h3>
          <p>
            {interpretation || "Interpretation pending..."}
          </p>
        </div>

      </div>
    </div>
  );
}