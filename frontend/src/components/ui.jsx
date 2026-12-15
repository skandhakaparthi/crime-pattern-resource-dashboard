import { AlertTriangle, Inbox, Loader2 } from "lucide-react";
import { LEVEL_STYLE } from "../utils";

export const Card = ({ title, subtitle, action, children, className = "" }) => (
  <section className={`rounded-2xl border border-ink-700 bg-ink-800 p-5 shadow-lg shadow-black/20 transition-colors hover:border-ink-600 ${className}`}>
    {(title || action) && (
      <header className="mb-4 flex items-start justify-between gap-3">
        <div>
          {title && <h3 className="text-sm font-semibold text-slate-100">{title}</h3>}
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {action}
      </header>
    )}
    {children}
  </section>
);

export const KpiCard = ({ icon: Icon, label, value, sub, accent = "text-brand" }) => (
  <div className="rounded-2xl border border-ink-700 bg-ink-800 p-5 shadow-lg shadow-black/20 transition-colors hover:border-ink-600">
    <div className="flex items-center gap-2 text-xs text-slate-400"><Icon size={16} className={accent} />{label}</div>
    <div className="mt-3 text-2xl font-semibold text-white">{value}</div>
    <div className="mt-1 truncate text-xs text-slate-400">{sub}</div>
  </div>
);

export const Loading = ({ label = "Loading data…" }) => (
  <div className="flex items-center justify-center gap-2 py-12 text-sm text-slate-400" role="status">
    <Loader2 className="animate-spin" size={18} /> {label}
  </div>
);

export const ErrorBox = ({ message, onRetry }) => (
  <div className="flex items-start gap-3 rounded-xl border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-200" role="alert">
    <AlertTriangle size={18} className="mt-0.5 shrink-0" />
    <div className="flex-1">{message}</div>
    {onRetry && <button onClick={onRetry} className="rounded-md border border-red-400/40 px-2 py-1 text-xs hover:bg-red-500/20">Retry</button>}
  </div>
);

export const Empty = ({ message = "No data for the selected filters." }) => (
  <div className="flex flex-col items-center gap-2 py-10 text-sm text-slate-400"><Inbox size={22} />{message}</div>
);

/** Renders loading / error / empty states around a useApi result. */
export function Async({ res, empty, children, minH = "" }) {
  if (res.loading && !res.data) return <div className={minH}><Loading /></div>;
  if (res.error) return <ErrorBox message={res.error} onRetry={res.reload} />;
  if (!res.data || (empty && empty(res.data))) return <Empty />;
  return <div className={res.loading ? "opacity-60 transition-opacity" : ""}>{children(res.data)}</div>;
}

export const LevelBadge = ({ level }) => (
  <span className={`inline-block rounded-full border px-2 py-0.5 text-xs ${LEVEL_STYLE[level] || LEVEL_STYLE["Insufficient data"]}`}>{level}</span>
);

export const PageHeader = ({ title, desc }) => (
  <div className="mb-5">
    <h1 className="text-xl font-semibold text-white">{title}</h1>
    {desc && <p className="mt-1 max-w-3xl text-sm text-slate-400">{desc}</p>}
  </div>
);

export const Disclaimer = () => (
  <p className="text-xs text-slate-400">
    <span className="mr-2 font-semibold uppercase tracking-wide text-brand-orange">Method note</span>
    Exploratory score · Provisional weights; not a validated prediction.
  </p>
);
