import { NavLink } from "react-router-dom";
import {
  Activity, BarChart3, FileText, Fingerprint, Home, Layers3, Scale,
  ScanSearch, Upload, WandSparkles,
} from "lucide-react";

const links = [
  { to: "/", label: "Home", icon: Home, end: true },
  { to: "/dashboard", label: "Dashboard", icon: BarChart3 },
  { to: "/upload", label: "Upload reviews", icon: Upload },
  { to: "/sentiment", label: "Sentiment analysis", icon: Activity },
  { to: "/aspects", label: "Aspect analysis", icon: Layers3 },
  { to: "/authenticity", label: "Review authenticity", icon: Fingerprint },
  { to: "/compare", label: "Product comparison", icon: Scale },
  { to: "/reports", label: "Reports & models", icon: FileText },
];

export default function Sidebar({ open, onNavigate }) {
  return (
    <>
      {open && <button className="sidebar-scrim" aria-label="Close navigation" onClick={onNavigate} />}
      <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
        <NavLink to="/" className="brand" onClick={onNavigate}>
          <span className="brand-mark"><ScanSearch size={21} /></span>
          <span><strong>ReviewIQ</strong><small>PRODUCT INTELLIGENCE</small></span>
        </NavLink>
        <div className="nav-caption">WORKSPACE</div>
        <nav className="nav-links">
          {links.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end} onClick={onNavigate} className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
              <Icon size={18} strokeWidth={1.8} /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="sidebar-ai"><WandSparkles size={17} /><span><b>AI analysis ready</b><small>Local models enabled</small></span><i /></div>
          <small className="sidebar-version">B.Tech AI & Data Science project</small>
        </div>
      </aside>
    </>
  );
}
