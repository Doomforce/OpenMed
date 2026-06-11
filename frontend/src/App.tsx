import { useState } from "react";
import "./styles.css";
import ResultsModal from "./components/ResultsModal";

export default function App() {
  // Form state
  const [name, setName] = useState("");
  const [age, setAge] = useState("");
  const [gender, setGender] = useState("");
  const [bodyPart, setBodyPart] = useState("");
  const [bloodPressure, setBloodPressure] = useState("");
  const [bloodSugar, setBloodSugar] = useState("");
  const [historyFile, setHistoryFile] = useState<File | null>(null);
  const [xrayFile, setXrayFile] = useState<File | null>(null);

  const muraBodyParts = [
    { value: "XR_ELBOW", label: "Elbow" },
    { value: "XR_FINGER", label: "Finger" },
    { value: "XR_FOREARM", label: "Forearm" },
    { value: "XR_HAND", label: "Hand" },
    { value: "XR_HUMERUS", label: "Humerus" },
    { value: "XR_SHOULDER", label: "Shoulder" },
    { value: "XR_WRIST", label: "Wrist" },
  ];

  // UI state
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [showModal, setShowModal] = useState(false);

  const isReady =
    name && age && gender && bodyPart && xrayFile;

  const handleAnalyze = async () => {
    if (!xrayFile) {
      console.log("No X-ray file selected.");
      return;
    }

    console.log("Analyze clicked.");
    setLoading(true);
    setResult(null);

    try {
      const formData = new FormData();

      formData.append("file", xrayFile);
      formData.append("name", name);
      formData.append("age", age);
      formData.append("gender", gender);
      formData.append("bodyPart", bodyPart);

      if (bloodPressure)
        formData.append("bloodPressure", bloodPressure);

      if (bloodSugar)
        formData.append("bloodSugar", bloodSugar);

      if (historyFile)
        formData.append("patientHistory", historyFile);

      console.log("Sending request to backend...");

      const response = await fetch(
        "http://localhost:8000/predict",
        {
          method: "POST",
          body: formData,
        }
      );

      console.log("Response status:", response.status);

      if (!response.ok) {
        throw new Error("Backend returned an error.");
      }

      const data = await response.json();
      console.log("Backend response:", data);

      setResult(data);
      setShowModal(true);
    } catch (error) {
      console.error("Error during analysis:", error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="form-page">
      <div className="form-container">

        <div className="brand">
          <h1>OpenMed</h1>
          <p>AI-assisted clinical intake and imaging analysis</p>
        </div>

        <div className="input-group">
          <label>Name</label>
          <input
            type="text"
            value={name}
            onChange={(e) =>
              setName(e.target.value)
            }
          />
        </div>

        <div className="input-group">
          <label>Age</label>
          <input
            type="number"
            value={age}
            onChange={(e) =>
              setAge(e.target.value)
            }
          />
        </div>

        <div className="input-group">
          <label>Gender</label>
          <select
            value={gender}
            onChange={(e) =>
              setGender(e.target.value)
            }
          >
            <option value="">
              Select Gender
            </option>
            <option>Male</option>
            <option>Female</option>
            <option>Other</option>
          </select>
        </div>

        <div className="input-group">
          <label>Body Part (For Imaging)</label>
          <select
            value={bodyPart}
            onChange={(e) =>
              setBodyPart(e.target.value)
            }
          >
            <option value="">
              Select Body Part
            </option>
            {muraBodyParts.map((part) => (
              <option key={part.value} value={part.value}>
                {part.label}
              </option>
            ))}
          </select>
        </div>

        <div className="input-group">
          <label>Blood Pressure</label>
          <input
            type="text"
            value={bloodPressure}
            onChange={(e) =>
              setBloodPressure(e.target.value)
            }
          />
        </div>

        <div className="input-group">
          <label>Blood Sugar (Optional)</label>
          <input
            type="number"
            value={bloodSugar}
            onChange={(e) =>
              setBloodSugar(e.target.value)
            }
          />
        </div>

        <div className="input-group">
          <label>Patient History</label>
          <label className="file-upload">
            Upload PDF or TXT
            <input
              type="file"
              accept=".pdf,.txt"
              hidden
              onChange={(e) =>
                setHistoryFile(
                  e.target.files?.[0] || null
                )
              }
            />
          </label>
        </div>

        <div className="input-group">
          <label>X-Ray Image</label>
          <label className="file-upload">
            Upload X-Ray Image
            <input
              type="file"
              accept="image/*,.dcm"
              hidden
              onChange={(e) =>
                setXrayFile(
                  e.target.files?.[0] || null
                )
              }
            />
          </label>
        </div>

        <button
          className="form-button"
          disabled={!isReady || loading}
          onClick={handleAnalyze}
        >
          {loading
            ? "Analyzing..."
            : "Analyze Case"}
        </button>

        <div className="warning-banner">
          <div className="warning-title">
            ⚠️ Important Usage Notice ⚠️
          </div>
          <div className="warning-text">
            For best results, upload DICOM
            medical images (.dcm). Standard
            formats such as JPEG or PNG may
            reduce model accuracy. AI outputs
            are assistive and require licensed
            clinical review.
          </div>
        </div>

      </div>

      {/* Spinner Overlay */}
      {loading && (
        <div className="loading-overlay">
          <div className="spinner"></div>
          <p>Analyzing case...</p>
        </div>
      )}

      {/* Results Modal */}
      {result && (
        <ResultsModal
          isOpen={showModal}
          onClose={() =>
            setShowModal(false)
          }
          patient={{
            name,
            age,
            gender,
            bodyPart,
          }}
          modelName={
            result?.gpt_ready_payload
              ?.model_output
              ?.model_name
          }
          findings={
            result?.gpt_ready_payload
              ?.model_output
              ?.top_ranked_findings || []
          }
          interpretation={result?.interpretation}
        />
      )}
    </div>
  );
}