import { useFilters } from "../FilterContext";
import { Card, PageHeader } from "../components/ui";
import { COMPONENTS } from "../utils";

export default function About() {
  const { meta } = useFilters();
  const d = meta.dataset;
  return (
    <>
      <PageHeader title="About Project" desc="College-level AI/ML project: state-level crime pattern analysis to support transparent public-safety resource planning." />
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <Card title="Scope and limits">
          <ul className="list-disc space-y-2 pl-5 text-sm text-slate-300">
            <li>Aggregated state/UT statistics only. No prediction or profiling of individuals.</li>
            <li>Registered crime depends on reporting and registration practices, which differ between states. Higher numbers can reflect better reporting.</li>
            <li>The score is an analytical planning indicator with provisional weights. It is not validated and should support, not replace, expert judgement.</li>
          </ul>
        </Card>
        <Card title="Loaded dataset">
          <p className="text-sm text-slate-300">{d.synthetic ? "Demonstration dataset" : d.label}</p>
          <p className="mt-1 text-xs text-slate-400">{d.rows} rows · {meta.years[0]}–{meta.years[meta.years.length - 1]} · {meta.states.length} states/UTs · {meta.categories.length} categories · population {d.has_population ? "available" : "missing"}</p>
          {d.synthetic && <p className="mt-2 rounded-lg bg-brand-orange/10 p-2 text-xs text-orange-200">Synthetic demonstration figures, not official NCRB statistics. Upload a verified dataset from the sidebar.</p>}
          {d.notes.map((n) => <p key={n} className="mt-1 text-xs text-slate-400">• {n}</p>)}
        </Card>
        <Card className="xl:col-span-2" title="Priority score calculation">
          <p className="font-mono text-sm text-brand-cyan">Score = w_trend × Trend + w_severity × Severity + w_rate × Rate &nbsp;(each component 0–100, min-max scaled across states)</p>
          <ul className="mt-3 space-y-2 text-sm text-slate-300">
            <li><b style={{ color: COMPONENTS[0].color }}>Trend (default 30%)</b>: average annual % change of the crime rate (least-squares slope ÷ mean) up to the selected year.</li>
            <li><b style={{ color: COMPONENTS[1].color }}>Severity (default 30%)</b>: case-weighted average severity of the crime mix. Weights: {Object.entries(meta.severity_weights).map(([k, v]) => `${k} ${v}`).join(", ")}; other categories 2.</li>
            <li><b style={{ color: COMPONENTS[2].color }}>Rate (default 40%)</b>: cases per lakh population, so states of different sizes are comparable.</li>
            <li>Missing components are dropped and the remaining weights re-normalised. Constant components scale to 0, so there is no division by zero. Levels: High ≥ {meta.thresholds.high}, Medium ≥ {meta.thresholds.medium}, otherwise Low.</li>
          </ul>
        </Card>
      </div>
    </>
  );
}
