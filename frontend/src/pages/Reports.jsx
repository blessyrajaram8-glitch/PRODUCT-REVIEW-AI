import { useEffect, useState } from "react";
import { AlertCircle, ArrowDownToLine, CheckCircle2, FileText, LoaderCircle, RotateCw } from "lucide-react";
import { getApi, postApi, downloadReport } from "../services/api.js";

function MetricCard({ metric }) {
  return <article className="metric-card"><div className="metric-card-header"><span>{metric.task_type.replaceAll("_", " ")}</span><span className="metric-f1">F1 {Math.round(metric.f1_score * 100)}%</span></div><h3>{metric.model_name}</h3><div className="metric-values"><span>Accuracy <b>{(metric.accuracy * 100).toFixed(1)}%</b></span><span>Precision <b>{(metric.precision * 100).toFixed(1)}%</b></span><span>Recall <b>{(metric.recall * 100).toFixed(1)}%</b></span></div><div className="metric-split">Train / validation / test: {metric.train_size} / {metric.val_size} / {metric.test_size}</div><p>{metric.notes}</p>{Array.isArray(metric.confusion_matrix) && <details><summary>Confusion matrix</summary><pre>{JSON.stringify(metric.confusion_matrix, null, 2)}</pre><small>Label order: {(metric.labels || []).join(", ")}</small></details>}</article>;
}

export default function ReportsPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState("");
  const [retraining, setRetraining] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  async function load() {
    setLoading(true); setError("");
    try { setData(await getApi("/dashboard")); }
    catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); }, []);

  async function exportFile(format) {
    setExporting(format); setError(""); setMessage("");
    try { await downloadReport(format); setMessage(`${format.toUpperCase()} report downloaded.`); }
    catch (e) { setError(e.message); }
    finally { setExporting(""); }
  }

  async function retrain() {
    setRetraining(true); setError(""); setMessage("");
    try {
      const result = await postApi("/retrain", {});
      setData((current) => current ? { ...current, model_status: { ...current.model_status, metrics: result.models } } : current);
      setMessage(result.message);
    } catch (e) { setError(e.message); }
    finally { setRetraining(false); }
  }

  const metrics = data?.model_status?.metrics || [];
  const transformer = data?.model_status?.transformer || "Unknown";
  return <div className="page-stack">
    <div className="page-intro"><span className="eyebrow dark-eyebrow">EXPORT & EVALUATION</span><h2>Evidence behind the insights</h2><p>Download analyzed review records or inspect model performance on held-out test data.</p></div>
    {error && <div className="alert alert-error"><AlertCircle size={16} />{error}</div>}
    {message && <div className="alert alert-success"><CheckCircle2 size={16} />{message}</div>}
    <div className="report-actions-grid">
      <article className="panel report-action-card"><span className="report-icon blue"><FileText size={19} /></span><h3>Review analysis report</h3><p>Export stored review text, sentiment, detected aspects, authenticity signals and explanation.</p><div className="button-row"><button className="button button-primary" onClick={() => exportFile("csv")} disabled={!!exporting}>{exporting === "csv" ? <LoaderCircle className="spin" size={15} /> : <ArrowDownToLine size={15} />} Export CSV</button><button className="button button-secondary" onClick={() => exportFile("pdf")} disabled={!!exporting}>{exporting === "pdf" ? <LoaderCircle className="spin" size={15} /> : <ArrowDownToLine size={15} />} Export PDF</button></div></article>
      <article className="panel report-action-card"><span className="report-icon purple"><RotateCw size={19} /></span><h3>Model evaluation</h3><p>Reproduce the train/validation/test evaluation process using the labeled development datasets.</p><button className="button button-secondary" onClick={retrain} disabled={retraining}>{retraining ? <><LoaderCircle className="spin" size={15} /> Evaluating models…</> : <><RotateCw size={15} /> Retrain & evaluate</>}</button></article>
    </div>
    <section className="panel model-status-panel"><div className="panel-heading"><div><h3>Runtime model status</h3><p>Current inference configuration from the API.</p></div><span className={`badge ${transformer.includes("active:") ? "genuine" : "neutral"}`}>{transformer.includes("active:") ? "Transformer active" : "Lightweight fallback"}</span></div><code>{transformer}</code><p className="muted-copy">Transformers may download model files on first use depending on your settings and network. If unavailable, the Scikit-learn sentiment model remains usable.</p></section>
    <div className="section-title-row"><div><h3>Evaluation metrics</h3><p>Reported scores are calculated from held-out test splits.</p></div><button className="icon-button" aria-label="Refresh model metrics" onClick={load}><RotateCw size={16} /></button></div>
    {loading ? <div className="loading-panel"><span className="spinner" /> Loading model metrics…</div> : <div className="metrics-grid">{metrics.map((metric, i) => <MetricCard key={`${metric.task_type}-${i}`} metric={metric} />)}</div>}
    <div className="info-note">The included labeled examples are a small, curated development dataset—not a representative benchmark. Metrics describe only the held-out portion of that dataset and should not be generalized to all reviews.</div>
  </div>;
}
