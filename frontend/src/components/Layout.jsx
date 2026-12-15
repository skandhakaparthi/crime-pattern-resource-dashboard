import { useState } from "react";
import { BarChart3, Info, LayoutDashboard, Map as MapIcon, Menu, PieChart, ShieldAlert, TrendingUp, Upload, X, MapPin } from "lucide-react";

export const NAV = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "trends", label: "Crime Trends", icon: TrendingUp },
  { id: "categories", label: "Crime Categories", icon: PieChart },
  { id: "state", label: "State Analysis", icon: MapPin },
  { id: "map", label: "India Crime Map", icon: MapIcon },
  { id: "priority", label: "Resource Priority", icon: ShieldAlert },
  { id: "about", label: "About Project", icon: Info },
];

export default function Layout({ page, onNavigate, dataset, onUpload, children }) {
  const [open, setOpen] = useState(false);
  const nav = (
    <nav className="flex flex-1 flex-col gap-1 p-3" aria-label="Main">
      {NAV.map(({ id, label, icon: Icon }) => (
        <button key={id} onClick={() => { onNavigate(id); setOpen(false); }} aria-current={page === id ? "page" : undefined}
          className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition-colors ${page === id ? "bg-brand/15 text-white ring-1 ring-brand/40" : "text-slate-400 hover:bg-ink-700 hover:text-slate-100"}`}>
          <Icon size={18} className={page === id ? "text-brand-cyan" : ""} /> {label}
        </button>
      ))}
      <button onClick={onUpload} className="mt-auto flex items-center gap-3 rounded-lg border border-ink-600 px-3 py-2.5 text-sm text-slate-300 hover:bg-ink-700">
        <Upload size={18} /> Upload dataset
      </button>
    </nav>
  );
  return (
    <div className="flex min-h-full">
      <aside className="sticky top-0 hidden h-screen w-64 shrink-0 flex-col border-r border-ink-700 bg-ink-900 lg:flex">
        <div className="flex items-center gap-3 border-b border-ink-700 p-4">
          <div className="rounded-lg bg-brand/20 p-2 text-brand-cyan"><BarChart3 size={20} /></div>
          <div className="text-sm font-semibold leading-tight text-white">Public-Safety<br />Resource Dashboard</div>
        </div>
        {nav}
      </aside>
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-black/60" onClick={() => setOpen(false)} />
          <aside className="relative flex h-full w-64 flex-col bg-ink-900">
            <button className="absolute right-3 top-3 text-slate-400" onClick={() => setOpen(false)} aria-label="Close menu"><X size={20} /></button>
            <div className="p-4 text-sm font-semibold text-white">Public-Safety Resource Dashboard</div>
            {nav}
          </aside>
        </div>
      )}
      <div className="min-w-0 flex-1">
        <header className="sticky top-0 z-30 flex items-center gap-3 border-b border-ink-700 bg-ink-950/90 px-4 py-3 backdrop-blur">
          <button className="lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu"><Menu size={22} /></button>
          <div className="min-w-0 flex-1 truncate text-xs text-slate-400">State-level statistical analysis · no individual-level data</div>
          {dataset && (
            <span title={dataset.synthetic ? "Synthetic demonstration data; not official NCRB data." : dataset.label}
              className={`max-w-[55%] truncate rounded-full border px-3 py-1 text-xs ${dataset.synthetic ? "border-brand-orange/50 bg-brand-orange/10 text-orange-200" : "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"}`}>
              {dataset.synthetic ? "DEMO DATA · Synthetic, not NCRB" : dataset.label}
            </span>
          )}
        </header>
        <main className="mx-auto max-w-7xl p-4 md:p-6">{children}</main>
      </div>
    </div>
  );
}
