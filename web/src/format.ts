// Display names and number formatting shared by every screen.

export const CLASS_INFO: Record<string, { name: string; hint: string }> = {
  benign: { name: "Benign", hint: "Normal substation polling" },
  recon: { name: "Recon", hint: "Scans for devices and registers" },
  query_flooding: { name: "Query flooding", hint: "Floods a device with requests" },
  payload_injection: { name: "Payload injection", hint: "Malformed bytes in the payload" },
  length_manipulation: { name: "Length manipulation", hint: "Lies in the MBAP length field" },
  false_data_injection: { name: "False data injection", hint: "Fake values in device replies" },
  frame_stacking: { name: "Frame stacking", hint: "Several Modbus frames in one packet" },
  brute_force_write: { name: "Brute-force write", hint: "Writes coil after coil" },
  replay: { name: "Replay", hint: "Re-sends recorded traffic" },
  delay_response: { name: "Delay response", hint: "Holds replies for seconds" },
};

export const SCENARIO_INFO: Record<string, string> = {
  benign: "Normal operation",
  external: "External attacker",
  "compromised-ied": "Compromised IED",
  "compromised-scada": "Compromised SCADA HMI",
};

export const className = (label: string) => CLASS_INFO[label]?.name ?? label;

export const int = (n: number) => n.toLocaleString("en-US");

export function compact(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}K`;
  return String(n);
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
