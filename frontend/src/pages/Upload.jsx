import { useState } from "react";
import { AlertCircle, CheckCircle2, FileSpreadsheet, LoaderCircle, UploadCloud } from "lucide-react";
import { postApi, uploadCsv } from "../services/api.js";
import AnalysisResult from "../components/AnalysisResult.jsx";

export default function UploadPage() {
  const [file, setFile] = useState(null);
  const [category, setCategory] = useState("Electronics");
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState(null);
  const [review, setReview] = useState("");
  const [productName, setProductName] = useState("");
  const [productId, setProductId] = useState("");
  const [rating, setRating] = useState("");
  const [singleResult, setSingleResult] = useState(null);
  const [singleLoading, setSingleLoading] = useState(false);
  const [error, setError] = useState("");

  async function submitUpload(e) {
    e.preventDefault();
    if (!file) return;
    setError(""); setUploading(true); setUploadResult(null);
    try { setUploadResult(await uploadCsv(file, category)); }
    catch (err) { setError(err.message); }
    finally { setUploading(false); }
  }

  async function submitReview(e) {
    e.preventDefault();
    setError(""); setSingleLoading(true); setSingleResult(null);
    try {
      setSingleResult(await postApi("/analyze", {
        product_id: productId.trim() || "CUSTOM-01",
        product_name: productName.trim() || "Custom Product",
        category,
        review_text: review.trim(),
        rating: rating ? Number(rating) : null,
        save_to_db: true,
      }));
    } catch (err) { setError(err.message); }
    finally { setSingleLoading(false); }
  }

  return <div className="page-stack">
    <div className="page-intro"><span className="eyebrow dark-eyebrow">BRING YOUR OWN DATA</span><h2>Start with a review—or a dataset</h2><p>Analyze an individual review or upload a CSV. New records are validated, preprocessed and analyzed before being saved to SQLite.</p></div>
    {error && <div className="alert alert-error"><AlertCircle size={16} />{error}</div>}
    <div className="upload-grid">
      <section className="panel form-panel"><div className="panel-heading"><div><span className="eyebrow dark-eyebrow">SINGLE REVIEW</span><h3>Analyze a review</h3><p>Save a new review and its analysis to your workspace.</p></div><span className="form-icon"><FileSpreadsheet size={18} /></span></div>
        <form className="form-stack" onSubmit={submitReview}>
          <div className="field-row"><label className="field-label">Product name<input className="text-input" value={productName} onChange={(e) => setProductName(e.target.value)} placeholder="e.g. AeroPhone X1" /></label><label className="field-label">Product ID<input className="text-input" value={productId} onChange={(e) => setProductId(e.target.value)} placeholder="e.g. PHONE-01" /></label></div>
          <label className="field-label">Category<input className="text-input" value={category} onChange={(e) => setCategory(e.target.value)} /></label>
          <label className="field-label">Review text<textarea className="review-textarea" rows="4" value={review} onChange={(e) => setReview(e.target.value)} required minLength={3} placeholder="What did the customer say?" /></label>
          <label className="field-label rating-field">Rating <select className="field-select" value={rating} onChange={(e) => setRating(e.target.value)}><option value="">Not provided</option>{[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n} stars</option>)}</select></label>
          <button className="button button-primary" disabled={singleLoading || review.trim().length < 3}>{singleLoading ? <><LoaderCircle className="spin" size={16} /> Analyzing…</> : "Analyze and save"}</button>
        </form>
      </section>
      <section className="panel form-panel"><div className="panel-heading"><div><span className="eyebrow dark-eyebrow">CSV IMPORT</span><h3>Upload review dataset</h3><p>CSV format supports review text, product details and optional metadata.</p></div><span className="form-icon"><UploadCloud size={18} /></span></div>
        <form onSubmit={submitUpload} className="form-stack">
          <label className="dropzone"><input type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0] || null)} /><UploadCloud size={24} /><b>{file?.name || "Choose a CSV file"}</b><span>or drop a CSV file here · up to your server’s upload limit</span></label>
          <label className="field-label">Default product category<input className="text-input" value={category} onChange={(e) => setCategory(e.target.value)} /></label>
          <div className="csv-fields"><b>Recognized columns</b><p>Product_ID · Product_Name · Review_Text · Rating · Review_Date · Reviewer_ID</p><small>Review_Text and either Product_ID or Product_Name are required. Missing optional values are handled during import.</small></div>
          <button className="button button-primary" disabled={uploading || !file}>{uploading ? <><LoaderCircle className="spin" size={16} /> Uploading & analyzing…</> : "Upload and analyze"}</button>
        </form>
      </section>
    </div>
    {uploadResult && <section className="panel upload-summary"><div className="success-heading"><CheckCircle2 size={19} /><div><h3>Import complete</h3><p>{uploadResult.filename} · {uploadResult.analyzed_count} reviews analyzed</p></div></div><div className="upload-stat-grid"><div><b>{uploadResult.total_rows}</b><span>Rows received</span></div><div><b>{uploadResult.valid_rows}</b><span>Valid reviews</span></div><div><b>{uploadResult.duplicate_rows}</b><span>Duplicate rows</span></div><div><b>{uploadResult.missing_values_handled}</b><span>Missing values handled</span></div></div>{uploadResult.preview?.length > 0 && <div className="table-scroll"><table><thead><tr><th>PRODUCT</th><th>REVIEW</th><th>RATING</th><th>STATUS</th></tr></thead><tbody>{uploadResult.preview.map((item) => <tr key={item.review_id}><td><b>{item.product_name}</b><small>{item.product_id}</small></td><td className="review-snippet">{item.review_text}</td><td>{item.rating ?? "—"}</td><td><span className="badge genuine">Analyzed</span></td></tr>)}</tbody></table></div>}</section>}
    {singleResult && <AnalysisResult result={singleResult} title="Saved review analysis" />}
  </div>;
}
