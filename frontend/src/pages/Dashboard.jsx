import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, AlertTriangle, ArrowDownRight, ArrowUpRight, MessageSquareText, Search, ShieldCheck, Star } from "lucide-react";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip, BarChart, Bar, CartesianGrid, XAxis, YAxis } from "recharts";
import { getApi } from "../services/api.js";

const sentimentColors = { Positive: "#27a77b", Negative: "#e56e67", Neutral: "#92a0b5" };
const fakeColors = ["#27a77b", "#ed9a54"];

function StatCard({ label, value, note, icon: Icon, color, trend }) {
  return <article className="stat-card"><div className="stat-top"><span>{label}</span><span className={`stat-icon ${color}`}><Icon size={18} /></span></div><div className="stat-value">{value ?? "—"}</div><div className="stat-note">{trend && <span className={trend === "up" ? "trend-up" : "trend-down"}>{trend === "up" ? <ArrowUpRight size={13} /> : <ArrowDownRight size={13} />}</span>}{note}</div></article>;
}

function ChartEmpty() { return <div className="chart-empty">Upload reviews to see analysis here.</div>; }

export default function Dashboard() {
  const [data, setData] = useState(null);
  const [reviews, setReviews] = useState([]);
  const [search, setSearch] = useState("");
  const [sentiment, setSentiment] = useState("All");
  const [category, setCategory] = useState("All");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadDashboard() {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams();
      if (category !== "All") params.set("category", category);
      const [summary, reviewData] = await Promise.all([
        getApi(`/dashboard?${params}`),
        getApi(`/reviews?limit=8${sentiment !== "All" ? `&sentiment=${encodeURIComponent(sentiment)}` : ""}${search ? `&search=${encodeURIComponent(search)}` : ""}${category !== "All" ? `&category=${encodeURIComponent(category)}` : ""}`),
      ]);
      setData(summary);
      setReviews(reviewData.reviews || []);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }

  useEffect(() => { loadDashboard(); }, [category, sentiment, search]);
  const categories = [...new Set((data?.uploads || []).map((upload) => upload.category).filter(Boolean))];
  const kpis = data?.kpis || {};
  const modelState = data?.model_status?.transformer || "model status unavailable";
  const fallback = modelState.includes("fallback") || modelState.includes("disabled");

  return <div className="dashboard-page">
    <div className="page-toolbar"><div><span className="eyebrow dark-eyebrow">YOUR REVIEW LANDSCAPE</span><h2>Good morning, analyst <span className="wave">✦</span></h2><p>Here’s what customers are saying across your products.</p></div><div className="toolbar-actions"><select aria-label="Filter by category" value={category} onChange={(e) => setCategory(e.target.value)}><option value="All">All categories</option>{categories.map((item) => <option key={item}>{item}</option>)}</select><button className="button button-primary" onClick={loadDashboard}><Activity size={15} /> Refresh data</button></div></div>
    {error && <div className="alert alert-error"><AlertTriangle size={17} />{error}<button onClick={loadDashboard}>Retry</button></div>}
    {fallback && !error && <div className="notice-banner"><span className="notice-dot" /><span><b>Lightweight sentiment model active</b><small>Transformer unavailable or disabled; predictions use the trained Scikit-learn baseline.</small></span><Link to="/reports">Model details</Link></div>}
    {loading && !data ? <div className="loading-panel"><span className="spinner" /> Loading analytics…</div> : <>
      <div className="stats-grid">
        <StatCard label="Reviews analyzed" value={kpis.analyzed_reviews ?? 0} note={`${kpis.user_uploaded_reviews ?? 0} uploaded`} icon={MessageSquareText} color="blue" trend="up" />
        <StatCard label="Positive sentiment" value={kpis.positive_reviews ?? 0} note={`${kpis.analyzed_reviews ? Math.round((kpis.positive_reviews / kpis.analyzed_reviews) * 100) : 0}% of analyzed`} icon={ArrowUpRight} color="green" trend="up" />
        <StatCard label="Negative sentiment" value={kpis.negative_reviews ?? 0} note="Reviews needing attention" icon={ArrowDownRight} color="red" trend="down" />
        <StatCard label="Neutral sentiment" value={kpis.neutral_reviews ?? 0} note="Balanced or mixed feedback" icon={MessageSquareText} color="purple" />
        <StatCard label="Potential risk signals" value={kpis.suspicious_reviews ?? 0} note="Requires human review" icon={ShieldCheck} color="amber" />
        <StatCard label="Average rating" value={data?.product_ratings?.length ? `${(data.product_ratings.reduce((n, p) => n + p.avg_rating, 0) / data.product_ratings.length).toFixed(1)} / 5` : "—"} note={`${data?.product_ratings?.length || 0} products tracked`} icon={Star} color="purple" />
      </div>
      <div className="chart-grid">
        <article className="panel chart-panel"><div className="panel-heading"><div><h3>Sentiment distribution</h3><p>Overall tone across analyzed reviews</p></div><span className="chart-tag">ALL REVIEWS</span></div>
          {data?.sentiment_distribution?.some((d) => d.value > 0) ? <div className="sentiment-chart"><ResponsiveContainer width="58%" height={220}><PieChart><Pie data={data.sentiment_distribution} dataKey="value" nameKey="name" innerRadius={62} outerRadius={88} paddingAngle={4} stroke="none">{data.sentiment_distribution.map((entry) => <Cell key={entry.name} fill={sentimentColors[entry.name]} />)}</Pie><Tooltip /></PieChart></ResponsiveContainer><div className="chart-legend">{data.sentiment_distribution.map((row) => <div key={row.name}><span><i style={{ background: sentimentColors[row.name] }} />{row.name}</span><b>{row.value}</b></div>)}</div></div> : <ChartEmpty />}
        </article>
        <article className="panel chart-panel"><div className="panel-heading"><div><h3>Aspect-wise sentiment</h3><p>What customers mention most often</p></div><span className="chart-tag">BY TOPIC</span></div>
          {data?.aspect_sentiment?.some((d) => d.total > 0) ? <ResponsiveContainer width="100%" height={248}><BarChart data={data.aspect_sentiment.filter((d) => d.total)} margin={{ top: 8, right: 8, bottom: 4, left: -18 }}><CartesianGrid stroke="#edf0f5" vertical={false} /><XAxis dataKey="aspect" tick={{ fontSize: 10, fill: "#8290a4" }} interval={0} angle={-20} textAnchor="end" height={54} /><YAxis allowDecimals={false} tick={{ fontSize: 11, fill: "#8290a4" }} /><Tooltip /><Bar dataKey="positive" name="Positive" fill="#27a77b" radius={[4, 4, 0, 0]} /><Bar dataKey="neutral" name="Neutral" fill="#aeb8c7" radius={[4, 4, 0, 0]} /><Bar dataKey="negative" name="Negative" fill="#e56e67" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer> : <ChartEmpty />}
        </article>
      </div>
      <div className="lower-grid">
        <article className="panel table-panel"><div className="panel-heading"><div><h3>Recent reviews</h3><p>Search and filter the latest analyzed feedback</p></div><Link className="text-link" to="/upload">Add reviews <ArrowUpRight size={14} /></Link></div>
          <div className="review-filters"><label className="search-field"><Search size={15} /><input placeholder="Search reviews or products" value={search} onChange={(e) => setSearch(e.target.value)} /></label><select value={sentiment} onChange={(e) => setSentiment(e.target.value)} aria-label="Filter sentiment"><option>All</option><option>Positive</option><option>Neutral</option><option>Negative</option></select></div>
          {loading && !reviews.length ? <div className="loading-inline"><span className="spinner" /> Loading reviews…</div> : reviews.length ? <div className="table-scroll"><table><thead><tr><th>PRODUCT / REVIEW</th><th>SENTIMENT</th><th>RATING</th><th>AUTHENTICITY</th></tr></thead><tbody>{reviews.map((r) => <tr key={r.review_id}><td><b>{r.product_name}</b><small className="review-snippet">{r.review_text}</small></td><td><span className={`badge ${String(r.sentiment_label).toLowerCase()}`}>{r.sentiment_label || "Pending"}</span></td><td>{r.rating ? <span className="rating-value"><Star size={13} fill="currentColor" />{r.rating.toFixed(1)}</span> : "—"}</td><td><span className={`badge ${r.fake_prediction === "Potentially suspicious" ? "warning" : "genuine"}`}>{r.fake_prediction || "Pending"}</span></td></tr>)}</tbody></table></div> : <div className="empty-table">No matching reviews found.</div>}
        </article>
        <article className="panel risk-panel"><div className="panel-heading"><div><h3>Review authenticity</h3><p>Signals—not a definitive fraud verdict</p></div><span className="risk-icon"><ShieldCheck size={18} /></span></div>
          {data?.fake_distribution?.some((d) => d.value) ? <><div className="risk-count">{kpis.suspicious_reviews ?? 0}<span> flagged for review</span></div><div className="risk-bar"><span style={{ width: `${kpis.analyzed_reviews ? (kpis.suspicious_reviews / kpis.analyzed_reviews) * 100 : 0}%` }} /></div><div className="risk-legend"><span><i className="dot dot-green" />Likely genuine <b>{kpis.genuine_reviews ?? 0}</b></span><span><i className="dot dot-amber" />Potentially suspicious <b>{kpis.suspicious_reviews ?? 0}</b></span></div></> : <ChartEmpty />}
          <Link className="button button-subtle full-width" to="/authenticity">Analyze a review <ArrowUpRight size={15} /></Link>
        </article>
      </div>
      <div className="insight-grid">
        <article className="panel chart-panel"><div className="panel-heading"><div><h3>Product rating analysis</h3><p>Average customer rating from available data</p></div><span className="chart-tag">OUT OF 5</span></div>
          {data?.product_ratings?.length ? <ResponsiveContainer width="100%" height={225}><BarChart data={data.product_ratings.slice(0, 7)} layout="vertical" margin={{ top: 4, right: 12, bottom: 4, left: 3 }}><CartesianGrid stroke="#edf0f5" horizontal={false} /><XAxis type="number" domain={[0, 5]} tick={{ fontSize: 10, fill: "#8290a4" }} /><YAxis type="category" dataKey="product_name" width={116} tick={{ fontSize: 9, fill: "#66778e" }} /><Tooltip formatter={(value) => [`${Number(value).toFixed(1)} / 5`, "Average rating"]} /><Bar dataKey="avg_rating" name="Average rating" fill="#6d83e7" radius={[0, 5, 5, 0]} barSize={15} /></BarChart></ResponsiveContainer> : <ChartEmpty />}
        </article>
        <article className="panel aspect-highlights"><div className="panel-heading"><div><h3>Customer priorities</h3><p>Most praised and criticized aspects</p></div><span className="chart-tag">ASPECT MENTIONS</span></div>
          <div className="highlight-columns">{[
            { title: "Most appreciated", entries: data?.most_appreciated_aspects || [], key: "positive", tone: "positive" },
            { title: "Most criticized", entries: data?.most_criticized_aspects || [], key: "negative", tone: "negative" },
          ].map((group) => {
            const max = Math.max(...group.entries.map((entry) => entry[group.key]), 1);
            return <div className="highlight-column" key={group.title}><h4>{group.title}</h4>{group.entries.length ? group.entries.slice(0, 4).map((entry) => <div className="highlight-item" key={entry.aspect}><div><span>{entry.aspect}</span><b>{entry[group.key]}</b></div><i><span className={group.tone} style={{ width: `${(entry[group.key] / max) * 100}%` }} /></i></div>) : <small className="muted-copy">No aspect feedback yet.</small>}</div>;
          })}</div>
        </article>
      </div>
    </>}
  </div>;
}
