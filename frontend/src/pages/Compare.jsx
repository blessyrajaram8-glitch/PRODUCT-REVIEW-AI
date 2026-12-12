import { useEffect, useState } from "react";
import { AlertCircle, ArrowRight, LoaderCircle, Scale } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { getApi, postApi } from "../services/api.js";

export default function ComparePage() {
  const [products, setProducts] = useState([]);
  const [left, setLeft] = useState("");
  const [right, setRight] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [loadingProducts, setLoadingProducts] = useState(true);

  useEffect(() => {
    getApi("/products").then((response) => {
      const entries = response.products || [];
      setProducts(entries);
      if (entries.length) {
        setLeft(entries[0].product_id);
        setRight(entries[1]?.product_id || "");
      }
    }).catch((e) => setError(e.message)).finally(() => setLoadingProducts(false));
  }, []);

  async function compare(e) {
    e.preventDefault();
    setError(""); setLoading(true);
    try { setResult(await postApi("/compare", { product_a_id: left, product_b_id: right })); }
    catch (e) { setError(e.message); setResult(null); }
    finally { setLoading(false); }
  }

  const a = result?.product_a;
  const b = result?.product_b;
  return <div className="page-stack">
    <div className="page-intro"><span className="eyebrow dark-eyebrow">SIDE-BY-SIDE PRODUCT ANALYSIS</span><h2>Which product resonates?</h2><p>Compare overall sentiment, ratings, aspect scores and suspicious-review signals from analyzed feedback.</p></div>
    <form className="panel compare-controls" onSubmit={compare}><span className="compare-icon"><Scale size={19} /></span><label className="field-label">Product A<select className="field-select" value={left} onChange={(e) => setLeft(e.target.value)} disabled={loadingProducts}><option value="">Select a product</option>{products.map((p) => <option key={p.product_id} value={p.product_id}>{p.product_name} · {p.product_id}</option>)}</select></label><span className="vs-label">VS</span><label className="field-label">Product B<select className="field-select" value={right} onChange={(e) => setRight(e.target.value)} disabled={loadingProducts}><option value="">Select a product</option>{products.map((p) => <option key={p.product_id} value={p.product_id}>{p.product_name} · {p.product_id}</option>)}</select></label><button className="button button-primary" disabled={loading || !left || !right || left === right}>{loading ? <LoaderCircle className="spin" size={16} /> : <>Compare <ArrowRight size={15} /></>}</button></form>
    {error && <div className="alert alert-error"><AlertCircle size={16} />{error}</div>}
    {!loadingProducts && products.length < 2 && <div className="info-note">Add reviews for at least two products before comparing them.</div>}
    {result && <div className="page-stack comparison-results">
      <div className="comparison-cards">{[a, b].map((p, index) => <article className={`panel product-score-card ${index === 0 ? "product-a" : "product-b"}`} key={p.product_id}><div className="product-card-top"><span className="product-badge">{index === 0 ? "PRODUCT A" : "PRODUCT B"}</span><span className="rating-value">★ {p.avg_rating.toFixed(1)}</span></div><h3>{p.product_name}</h3><small>{p.category} · {p.total_reviews} reviews</small><div className="score-main"><div><b>{p.overall_sentiment_score}</b><span>Sentiment score</span></div><div><b>{p.positive_pct}%</b><span>Positive sentiment</span></div><div><b>{p.suspicious_pct}%</b><span>Potential risk signals</span></div></div></article>)}</div>
      <section className="panel chart-panel"><div className="panel-heading"><div><h3>Sentiment by aspect</h3><p>Relative aspect sentiment score (0–100), based on available review mentions</p></div></div><ResponsiveContainer width="100%" height={340}><BarChart data={result.chart_data} margin={{ top: 10, right: 12, bottom: 6, left: -12 }}><CartesianGrid stroke="#edf0f5" vertical={false} /><XAxis dataKey="metric" tick={{ fontSize: 11, fill: "#8290a4" }} interval={0} angle={-18} textAnchor="end" height={66} /><YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#8290a4" }} /><Tooltip /><Legend /><Bar dataKey="product_a" name={a.product_name} fill="#466fee" radius={[4, 4, 0, 0]} /><Bar dataKey="product_b" name={b.product_name} fill="#2ab18a" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></section>
      <div className="recommendation"><span>COMPARISON SUMMARY</span><p>{result.summary}</p><small>Based on current stored review data; sparse aspect coverage can affect comparisons.</small></div>
    </div>}
  </div>;
}
