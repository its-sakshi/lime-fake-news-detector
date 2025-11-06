

"use client";
import { useState } from "react";

export default function Home() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const analyzeNews = async () => {
    if (!text.trim()) {
      setErrorMsg("Please enter a news headline or article.");
      return;
    }
    setLoading(true);
    setErrorMsg("");
    setResult(null);
    try {
      const res = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ headline: text }),
      });

      if (!res.ok) throw new Error(`Backend error: ${res.statusText}`);

      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
      setErrorMsg("Failed to contact backend. Make sure backend is running.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: 20, maxWidth: 800, margin: "0 auto", fontFamily: "sans-serif" }}>
      <h1>📰 LIME Fake News Detector</h1>
      <textarea
        style={{ width: "100%", minHeight: 140, padding: 10 }}
        placeholder="Paste your news article or headline..."
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <div style={{ marginTop: 10 }}>
        <button
          onClick={analyzeNews}
          style={{ padding: "8px 12px", cursor: "pointer" }}
          disabled={loading}
        >
          {loading ? "Analyzing..." : "Check News"}
        </button>
      </div>

      {errorMsg && (
        <div style={{ marginTop: 20, color: "red", fontWeight: "bold" }}>{errorMsg}</div>
      )}

      {result && (
  <div style={{ marginTop: 20, padding: 12, border: "1px solid #ddd", borderRadius: 6 }}>
    <div>
      <strong>Prediction: </strong>
      <span
        style={{
          color: result.prediction.toLowerCase() === "real" ? "green" : "red",
          fontWeight: "bold",
          fontSize: "1.1em",
        }}
      >
        {result.prediction.toLowerCase() === "real" ? "✅ REAL NEWS" : "🚨 FAKE NEWS"}
      </span>
    </div>
    <div style={{ marginTop: 4 }}>
      <strong>Confidence:</strong>{" "}
      <span style={{ color: "gray" }}>
        {(result.confidence * 100).toFixed(2)}%
      </span>
    </div>
  </div>
)}
         
    </div>
  );
}
