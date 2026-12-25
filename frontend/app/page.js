"use client";
import { useState } from "react";

const OPTIONS = [
  ["gray", "Grayscale"],
  ["binary", "Black & White"],
  ["brighter", "Brighter"],
  ["darker", "Darker"],
  ["stretch", "Improve Contrast"],
  ["equalize", "Improve Contrast (Gray)"],
  ["exposure", "Fix Dark / Bright"],
  ["median", "Remove Noise (Salt & Pepper)"],
  ["average", "Blur / Smooth"],
  ["gaussian_low", "Smooth (Gaussian Low Pass)"],
  ["butterworth_low", "Smooth (Butterworth Low Pass)"],
  ["sobel", "Detect Edges"],
  ["laplacian", "Detect Fine Edges"],
  ["sharpen", "Sharpen"],
  ["ideal_low", "Ideal Low Pass"],
  ["ideal_high", "Ideal High Pass"],
  ["gaussian_high", "Gaussian High Pass"],
  ["edge_seg", "Separate Objects (Edges)"],
  ["knn_seg", "Separate by Color (KNN)"],
];

const controlStyles = "rounded-lg border border-slate-700 bg-slate-800 px-4 py-2";
const buttonStyles = "rounded-lg bg-blue-500 px-7 py-2 text-white hover:bg-blue-600 disabled:cursor-not-allowed disabled:opacity-50";

function ImageCard({ title, src, placeholder }) {
  return (
    <div className="rounded-xl bg-slate-800 p-4">
      <h2 className="mb-3 font-semibold">{title}</h2>
      {src ? (
        <img src={src} alt={title} className="h-80 w-full object-contain" />
      ) : (
        <p className="flex h-80 items-center justify-center text-slate-400">{placeholder}</p>
      )}
    </div>
  );
}

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Home() {
  const [file, setFile] = useState(null);
  const [original, setOriginal] = useState("");
  const [result, setResult] = useState("");
  const [filter, setFilter] = useState("gray");
  const [loading, setLoading] = useState(false);

  function handleFile(e) {
    const selected = e.target.files[0];
    if (!selected) return;
    setFile(selected);
    setOriginal(URL.createObjectURL(selected));
    setResult("");
  }

  async function handleApply() {
    setLoading(true);
    setResult("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("filter_name", filter);

      const res = await fetch("http://localhost:8000/process", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error();
      setResult(URL.createObjectURL(await res.blob()));
    } catch {
      alert("Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-900 px-4 py-10 text-center text-slate-200">
      <h1 className="text-3xl font-bold">Image Processing Studio</h1>

      <div className="my-6 flex flex-wrap justify-center gap-3">
        <input type="file" accept="image/png, image/jpeg" onChange={handleFile} className={controlStyles} />
        <select value={filter} onChange={(e) => setFilter(e.target.value)} disabled={loading} className={controlStyles}>
          {OPTIONS.map(([value, label]) => (
            <option key={value} value={value}>{label}</option>
          ))}
        </select>
        <button onClick={handleApply} disabled={!file || loading} className={buttonStyles}>
          {loading ? "Processing..." : "Apply"}
        </button>
      </div>

      {original && (
        <div className="mx-auto mb-6 grid max-w-5xl gap-5 md:grid-cols-2">
          <ImageCard title="Original" src={original} />
          <ImageCard title="Result" src={result} placeholder={loading ? "Processing..." : "Click Apply"} />
        </div>
      )}

      {result && (
        <a href={result} download="result.png" className={`${buttonStyles} inline-block`}>
          Download
        </a>
      )}
    </main>
  );
}
