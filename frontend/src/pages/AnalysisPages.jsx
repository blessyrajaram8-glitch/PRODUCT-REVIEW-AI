import { useState } from "react";
import { AlertCircle, ArrowRight, LoaderCircle, ScanSearch } from "lucide-react";
import { postApi } from "../services/api.js";
import AnalysisResult from "../components/AnalysisResult.jsx";

function ReviewInput({ children, onSubmit, loading, text, setText, description }) {
  return <div className="analysis-layout">
    <section className="panel form-panel">
      <div className="panel-heading"><div><span className="eyebrow dark-eyebrow">TEXT ANALYSIS</span><h3>Paste a product review</h3><p>{description}</p></div><span className="form-icon"><ScanSearch size={18} /></span></div>
      <label className="field-label" htmlFor="review-text">Review text</label>
      <textarea id="review-text" className="review-textarea" rows="6" maxLength="4000" value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. The camera takes sharp pictures, but battery life is disappointing." />
      <div className="field-meta"><span>Include a complete review for more helpful results.</span><span>{text.length}/4000</span></div>
      {children}
      <button className="button button-primary submit-button" onClick={onSubmit} disabled={loading || text.trim().length < 2}>{loading ? <><LoaderCircle className="spin" size={16} /> Analyzing…</> : <>Analyze review <ArrowRight size={16} /></>}</button>
    </section>
  </div>;
}

function useReviewText() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function run(path, extra = {}) {
    setError("");
    setResult(null);
    setLoading(true);
    try { setResult(await postApi(path, { review_text: text.trim(), ...extra })); }
    catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }
  return { text, setText, result, error, loading, run };
}

export function SentimentPage() {
  const state = useReviewText();
  return <div className="page-stack">
    <div className="page-intro"><span className="eyebrow dark-eyebrow">SENTIMENT CLASSIFICATION</span><h2>Understand the overall tone</h2><p>Classify a review as positive, negative, or neutral and inspect the model’s confidence distribution.</p></div>
    <ReviewInput {...state} onSubmit={() => state.run("/sentiment")} loading={state.loading} description="Run overall sentiment classification with confidence scores." />
    {state.error && <div className="alert alert-error"><AlertCircle size={16} />{state.error}</div>}
    <AnalysisResult result={state.result} title="Sentiment result" />
    {!state.result && !state.error && <div className="info-note">Analysis uses the configured contextual model when available, with a trained Scikit-learn fallback.</div>}
  </div>;
}

export function AspectPage() {
  const state = useReviewText();
  return <div className="page-stack">
    <div className="page-intro"><span className="eyebrow dark-eyebrow">ASPECT-BASED SENTIMENT</span><h2>Find the detail behind the opinion</h2><p>Analyze each product aspect independently. Multiple aspects and mixed sentiment can be identified in a single review.</p></div>
    <ReviewInput {...state} onSubmit={() => state.run("/aspect-analysis")} loading={state.loading} description="Extract aspects and classify each evidence clause separately." />
    {state.error && <div className="alert alert-error"><AlertCircle size={16} />{state.error}</div>}
    <AnalysisResult result={state.result} title="Aspect-level findings" />
    {state.result && !state.result.aspects?.length && <div className="info-note">No product aspects were confidently identified in this text. Try adding specific comments about the camera, battery, display, price, performance, quality, delivery, or service.</div>}
  </div>;
}

export function AuthenticityPage() {
  const state = useReviewText();
  const [rating, setRating] = useState("");
  const [reviewerId, setReviewerId] = useState("");
  return <div className="page-stack">
    <div className="page-intro"><span className="eyebrow dark-eyebrow">REVIEW AUTHENTICITY</span><h2>Look for patterns worth checking</h2><p>The model estimates whether a review contains suspicious signals. This is not a determination that a review is fake.</p></div>
    <ReviewInput {...state} onSubmit={() => state.run("/fake-review-detection", { rating: rating ? Number(rating) : null, reviewer_id: reviewerId || null })} loading={state.loading} description="Optional metadata can help the model assess rating consistency and reviewer activity.">
      <div className="field-row">
        <label className="field-label">Star rating <select className="field-select" value={rating} onChange={(e) => setRating(e.target.value)}><option value="">Not provided</option>{[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n} stars</option>)}</select></label>
        <label className="field-label">Reviewer ID <input className="text-input" value={reviewerId} onChange={(e) => setReviewerId(e.target.value)} placeholder="Optional" /></label>
      </div>
    </ReviewInput>
    {state.error && <div className="alert alert-error"><AlertCircle size={16} />{state.error}</div>}
    <AnalysisResult result={state.result} title="Review signal assessment" />
    <div className="caution-note"><AlertCircle size={16} /><span><b>Use responsibly.</b> Suspicious-review predictions can be wrong and must not be used as evidence or as an automatic basis for removing a review.</span></div>
  </div>;
}
