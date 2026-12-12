import { Suspense, lazy, useState } from "react";
import { Menu, Bell, ArrowUpRight } from "lucide-react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import Sidebar from "./components/Sidebar.jsx";
import Home from "./pages/Home.jsx";

const Dashboard = lazy(() => import("./pages/Dashboard.jsx"));
const UploadPage = lazy(() => import("./pages/Upload.jsx"));
const SentimentPage = lazy(() => import("./pages/AnalysisPages.jsx").then((pages) => ({ default: pages.SentimentPage })));
const AspectPage = lazy(() => import("./pages/AnalysisPages.jsx").then((pages) => ({ default: pages.AspectPage })));
const AuthenticityPage = lazy(() => import("./pages/AnalysisPages.jsx").then((pages) => ({ default: pages.AuthenticityPage })));
const ComparePage = lazy(() => import("./pages/Compare.jsx"));
const ReportsPage = lazy(() => import("./pages/Reports.jsx"));

const titles = {
  "/": ["Welcome to ReviewIQ", "Turn customer feedback into product insight."],
  "/dashboard": ["Overview", "A live view of customer voice and review quality."],
  "/upload": ["Upload reviews", "Analyze your own product feedback data."],
  "/sentiment": ["Sentiment analysis", "Understand the tone behind every review."],
  "/aspects": ["Aspect-based analysis", "See what customers think about each product detail."],
  "/authenticity": ["Review authenticity", "Identify signals associated with suspicious reviews."],
  "/compare": ["Product comparison", "Compare customer perception across products."],
  "/reports": ["Reports & models", "Export your findings and inspect model evaluation."],
};

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();
  const [title, subtitle] = titles[location.pathname] || titles["/dashboard"];

  return (
    <div className="app-shell">
      <Sidebar open={sidebarOpen} onNavigate={() => setSidebarOpen(false)} />
      <main className="main-shell">
        <header className="topbar">
          <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setSidebarOpen(true)}><Menu size={20} /></button>
          <div className="topbar-heading"><h1>{title}</h1><p>{subtitle}</p></div>
          <div className="topbar-actions"><span className="live-pill"><i /> API workspace</span><button className="icon-button" title="Workspace status"><Bell size={18} /></button></div>
        </header>
        <div className="page-content">
          <Suspense fallback={<div className="loading-panel"><span className="spinner" /> Loading page…</div>}>
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/dashboard" element={<Dashboard />} />
              <Route path="/upload" element={<UploadPage />} />
              <Route path="/sentiment" element={<SentimentPage />} />
              <Route path="/aspects" element={<AspectPage />} />
              <Route path="/authenticity" element={<AuthenticityPage />} />
              <Route path="/compare" element={<ComparePage />} />
              <Route path="/reports" element={<ReportsPage />} />
              <Route path="*" element={<Navigate to="/dashboard" replace />} />
            </Routes>
          </Suspense>
          <footer className="page-footer"><span>ReviewIQ · AI Product Review Analysis</span><span>Insights, not verdicts <ArrowUpRight size={13} /></span></footer>
        </div>
      </main>
    </div>
  );
}
