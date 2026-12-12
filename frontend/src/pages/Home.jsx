import { Link } from "react-router-dom";
import { ArrowRight, BarChart3, Fingerprint, Layers3, Sparkles } from "lucide-react";

const features = [
  { icon: Layers3, title: "Aspect-level insight", text: "Separate opinions about camera, battery, display, value and more—even when one review mentions several." },
  { icon: Fingerprint, title: "Review risk signals", text: "Surface duplicates, rating mismatches and behavioral patterns as indicators, never as proof of fraud." },
  { icon: BarChart3, title: "Product analytics", text: "Explore sentiment, customer priorities and product comparisons in an interactive dashboard." },
];

export default function Home() {
  return (
    <div className="home-page">
      <section className="hero-panel">
        <div className="hero-copy">
          <span className="eyebrow"><Sparkles size={14} /> AI-POWERED REVIEW INTELLIGENCE</span>
          <h2>Listen beyond the<br /><em>star rating.</em></h2>
          <p>Understand what customers really think about every product detail. Analyze review sentiment, surface aspect-level feedback, and spot patterns that may warrant a closer look.</p>
          <div className="hero-actions"><Link className="button button-light" to="/dashboard">Explore dashboard <ArrowRight size={16} /></Link><Link className="button button-outline" to="/upload">Analyze your reviews</Link></div>
          <div className="hero-footnote"><i /> Your analysis runs locally with the configured models and SQLite data.</div>
        </div>
        <div className="hero-visual" aria-hidden="true">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" />
          <div className="insight-card"><div className="insight-head"><span className="mini-logo"><Sparkles size={13} /></span><span>REVIEW INSIGHT</span><i /></div><h3>“The camera is excellent,<br />but the battery drains fast.”</h3><div className="insight-row"><span><i className="dot dot-green" /> Camera</span><b>Positive</b><small>92%</small></div><div className="insight-row"><span><i className="dot dot-red" /> Battery</span><b className="text-red">Negative</b><small>88%</small></div><div className="insight-footer"><span>ASPECT ANALYSIS</span><span><Sparkles size={12} /> AI analyzed</span></div></div>
          <div className="floating-chip chip-one"><span className="chip-icon green"><BarChart3 size={15} /></span><span><b>Sentiment</b><small>Positive trend</small></span></div>
          <div className="floating-chip chip-two"><span className="chip-icon purple"><Fingerprint size={15} /></span><span><b>Review signals</b><small>Transparent & explainable</small></span></div>
        </div>
      </section>
      <section className="feature-section"><div className="section-heading"><span className="eyebrow dark-eyebrow">ONE WORKSPACE. CLEARER DECISIONS.</span><h2>From raw reviews to useful signals</h2><p>Tools for exploring customer feedback with transparent, explainable analysis.</p></div>
        <div className="feature-grid">{features.map(({ icon: Icon, title, text }) => <article className="feature-card" key={title}><span className="feature-icon"><Icon size={20} /></span><h3>{title}</h3><p>{text}</p><Link to="/dashboard">Explore insights <ArrowRight size={14} /></Link></article>)}</div>
      </section>
    </div>
  );
}
