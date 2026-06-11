import { createContext, useContext, useState} from "react";
import type { ReactNode } from "react";
interface VitalData {
  name: string;
  age: string;
  gender: string;
  bloodPressure: string;
}

interface PatientState {
  vitalData: VitalData;
  historyUploaded: boolean;
  setVitalData: (data: VitalData) => void;
  setHistoryUploaded: (status: boolean) => void;
}

const defaultVitalData: VitalData = {
  name: "",
  age: "",
  gender: "",
  bloodPressure: "",
};

const PatientContext = createContext<PatientState | undefined>(undefined);

export const PatientProvider = ({ children }: { children: ReactNode }) => {
  const [vitalData, setVitalData] = useState<VitalData>(defaultVitalData);
  const [historyUploaded, setHistoryUploaded] = useState<boolean>(false);

  return (
    <PatientContext.Provider
      value={{
        vitalData,
        historyUploaded,
        setVitalData,
        setHistoryUploaded,
      }}
    >
      {children}
    </PatientContext.Provider>
  );
};

export const usePatient = () => {
  const context = useContext(PatientContext);
  if (!context) {
    throw new Error("usePatient must be used within PatientProvider");
  }
  return context;
};