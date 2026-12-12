import { AlertTriangle, CheckCircle2, Fingerprint, Layers3, MessageCircle, Sparkles } from "lucide-react";

export default function AnalysisResult({ result, title = "Analysis result" }) {
  if (!result) return null;
  const suspicious = result.fake_prediction === "Potentially suspicious" || result.prediction === "Potentially suspicious";
  const hasAuthenticity = Boolean(result.fake_prediction || result.prediction);
  const aspects = result.aspects || [];
  const hasAspectAnalysis = Array.isArray(result.aspects)
    && (result.total_aspects_detected !== undefined || result.sentiment_label !== undefined);

  return <section className="panel result-panel">
    <div className="panel-heading"><div><span className="eyebrow dark-eyebrow">MODEL OUTPUT</span><h3>{title}</h3></div><span className="result-sparkle"><Sparkles size={16} /></span></div>
    {result.review_text && <blockquote className="result-quote">“{result.review_text}”</blockquote>}
    {(result.sentiment_label || hasAuthenticity || hasAspectAnalysis) && <div className="result-metrics">
      {result.sentiment_label && <div className="result-metric"><span className="result-metric-icon sentiment-icon"><MessageCircle size={16} /></span><small>Overall sentiment</small><b className={`sentiment-text ${result.sentiment_label.toLowerCase()}`}>{result.sentiment_label}</b><span>{Math.round((result.sentiment_confidence ?? result.confidence ?? 0) * 100)}% confidence</span></div>}
      {hasAuthenticity && <div className="result-metric"><span className={`result-metric-icon ${suspicious ? "warning-icon" : "genuine-icon"}`}><Fingerprint size={16} /></span><small>Review signal</small><b className={suspicious ? "text-amber" : "text-green"}>{result.fake_prediction || result.prediction}</b><span>{result.fake_confidence != null || result.confidence != null ? `${Math.round((result.fake_confidence ?? result.confidence) * 100)}% confidence` : "Use signals as a prompt to review"}</span></div>}
      {hasAspectAnalysis && <div className="result-metric"><span className="result-metric-icon aspect-icon"><Layers3 size={16} /></span><small>Aspects found</small><b>{aspects.length}</b><span>Product dimensions identified</span></div>}
    </div>}
    {result.sentiment_label && result.probabilities && <div className="probability-row"><b>Sentiment confidence</b>{Object.entries(result.probabilities).map(([label, probability]) => <span key={label} className="probability-chip">{label}<b>{Math.round(probability * 100)}%</b></span>)}</div>}
    {aspects.length > 0 && <div className="result-aspects"><h4>Aspect-level findings</h4>{aspects.map((item) => <div className="aspect-result-row" key={`${item.aspect}-${item.evidence_clause}`}><span className="aspect-name">{item.aspect}</span><span className={`badge ${item.sentiment.toLowerCase()}`}>{item.sentiment}</span><span className="aspect-evidence">“{item.evidence_clause}”</span><small>{Math.round(item.confidence * 100)}%</small></div>)}</div>}
    {result.signals?.length > 0 && <div className={`signal-box ${suspicious ? "signal-warning" : ""}`}><div>{suspicious ? <AlertTriangle size={16} /> : <CheckCircle2 size={16} />}<b>Interpretation signals</b></div><ul>{result.signals.map((signal) => <li key={signal}>{signal}</li>)}</ul></div>}
    {result.explanation && <div className="explanation-box"><b>Explanation</b><p>{result.explanation}</p></div>}
    {result.model_used || result.sentiment_model_used ? <p className="model-note">Model: {result.model_used || result.sentiment_model_used}{result.is_fallback ? " · lightweight fallback" : ""}</p> : null}
  </section>;
}
