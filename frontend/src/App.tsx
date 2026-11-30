import { useEffect, useMemo, useRef, useState } from 'react';
import type { ElementType, ReactNode } from 'react';
import {
  Activity, ArrowDownRight, ArrowRight, ArrowUpRight, BarChart3, Bell,
  BrainCircuit, Check, CheckCircle2, ChevronDown, CircleHelp, Clock3,
  CloudUpload, Command, Database, Download, FileBarChart2, FileSpreadsheet,
  FlaskConical, Gauge, History, LayoutDashboard, ListFilter, Loader2,
  Menu, MoreHorizontal, Play, Plus, Search, Settings2, ShieldCheck,
  SlidersHorizontal, Sparkles, Target, Trash2, Trophy, Upload, X, Zap,
} from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie,
  PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { api } from './api';
import type {
  DatasetUpload, EvaluationEvent, EvaluationSummary, Experiment,
  Inspection, LeaderboardRow, Overview, ReportFile, TournamentResult,
} from './types';

const NAV = [
  { label: 'Overview', icon: LayoutDashboard, group: 'WORKSPACE' },
  { label: 'New experiment', icon: Plus, group: 'WORKSPACE' },
  { label: 'Model leaderboard', icon: Trophy, group: 'WORKSPACE' },
  { label: 'Dataset explorer', icon: Database, group: 'WORKSPACE' },
  { label: 'Experiment history', icon: History, group: 'WORKSPACE' },
  { label: 'Agent monitoring', icon: Activity, group: 'SYSTEM' },
  { label: 'Reports', icon: FileBarChart2, group: 'SYSTEM' },
];

const COLORS = ['#D9F36A', '#8FD4C3', '#A6B3FF', '#E4A77B'];
const fmt = (value: number) => `${(value * 100).toFixed(1)}%`;

function App() {
  const [page, setPage] = useState('Overview');
  const [overview, setOverview] = useState<Overview | null>(null);
  const [history, setHistory] = useState<Experiment[]>([]);
  const [events, setEvents] = useState<EvaluationEvent[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationSummary | null>(null);
  const [reports, setReports] = useState<ReportFile[]>([]);
  const [health, setHealth] = useState<{ status: string; ollama: boolean; model: string } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [mobileNav, setMobileNav] = useState(false);
  const [latestResult, setLatestResult] = useState<TournamentResult | null>(null);
  const [globalSearch, setGlobalSearch] = useState('');

  const refresh = async () => {
    setLoading(true);
    setError('');
    try {
      const [o, h, m, r, s] = await Promise.all([
        api.overview(), api.history(100), api.monitoring(), api.reports(), api.health(),
      ]);
      setOverview(o); setHistory(h); setEvents(m.events); setEvaluation(m.summary);
      setReports(r); setHealth(s);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to connect to Model Arena API.');
    } finally {
      setLoading(false);
    }
  };

  const deleteExperiment = async (id: number) => {
    if (!window.confirm(`Delete experiment #${id}?`)) return;
    try {
      await api.deleteExperiment(id);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to delete experiment.');
    }
  };

  const clearHistory = async () => {
    if (!history.length) return;
    if (!window.confirm(`Delete all ${history.length} experiments from history? This cannot be undone.`)) return;
    try {
      await api.clearHistory();
      setLatestResult(null);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to clear experiment history.');
    }
  };

  useEffect(() => { void refresh(); }, []);

  const navigate = (next: string) => {
    setPage(next);
    setMobileNav(false);
    setError('');
  };

  const shellProps = { page, navigate, health, mobileNav, setMobileNav };

  return (
    <div className="app-shell">
      <Sidebar {...shellProps} />
      <main className="main-shell">
        <Topbar page={page} globalSearch={globalSearch} setGlobalSearch={setGlobalSearch} onMenu={() => setMobileNav(true)} onRefresh={refresh} />
        <div className="page-wrap">
          {error && <div className="alert alert-error"><X size={16} /> <span>{error}</span><button onClick={() => void refresh()}>Retry</button></div>}
          {page === 'Overview' && <OverviewPage overview={overview} history={history} evaluation={evaluation} loading={loading} navigate={navigate} latestResult={latestResult} onDeleteExperiment={deleteExperiment} />}
          {page === 'New experiment' && <NewExperimentPage onCompleted={(result) => { setLatestResult(result); void refresh(); }} />}
          {page === 'Model leaderboard' && <LeaderboardPage history={history} latestResult={latestResult} />}
          {page === 'Dataset explorer' && <DatasetExplorerPage />}
          {page === 'Experiment history' && <HistoryPage history={history} search={globalSearch} onDeleteExperiment={deleteExperiment} onClearHistory={clearHistory} />}
          {page === 'Agent monitoring' && <MonitoringPage events={events} summary={evaluation} />}
          {page === 'Reports' && <ReportsPage reports={reports} onRefresh={refresh} />}
        </div>
      </main>
    </div>
  );
}

type SidebarProps = {
  page: string;
  navigate: (page: string) => void;
  health: { status: string; ollama: boolean; model: string } | null;
  mobileNav: boolean;
  setMobileNav: (value: boolean) => void;
};

function Sidebar({ page, navigate, health, mobileNav, setMobileNav }: SidebarProps) {
  return (
    <>
      {mobileNav && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileNav(false)} />}
      <aside className={`sidebar ${mobileNav ? 'sidebar-open' : ''}`}>
        <div className="brand-row">
          <div className="brand-symbol"><Trophy size={19} strokeWidth={2.4} /></div>
          <div><div className="brand-name">model<span>arena</span></div><div className="brand-caption">INTELLIGENT ML WORKSPACE</div></div>
          <button className="icon-button sidebar-close" onClick={() => setMobileNav(false)}><X size={17} /></button>
        </div>
        <div className="workspace-switch"><div className="workspace-avatar">MA</div><div><b>Personal workspace</b><small>Local environment</small></div><ChevronDown size={15} /></div>
        {['WORKSPACE', 'SYSTEM'].map((group) => (
          <div className="nav-group" key={group}>
            <div className="nav-label">{group}</div>
            {NAV.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;
              return <button key={item.label} className={`nav-item ${page === item.label ? 'active' : ''}`} onClick={() => navigate(item.label)}><Icon size={17} strokeWidth={1.8} /><span>{item.label}</span>{item.label === 'New experiment' && <Plus size={14} className="nav-trailing" />}</button>;
            })}
          </div>
        ))}
        <div className="sidebar-spacer" />
        <div className="engine-card">
          <div className="engine-head"><span className="status-dot" /> LOCAL ENGINE <span className="live-label">{health?.ollama ? 'ONLINE' : 'CHECK'}</span></div>
          <div className="engine-model"><BrainCircuit size={17} /><div><b>Gemma 3 · 4B</b><small>{health?.ollama ? 'Ready for reasoning' : 'Ollama not verified'}</small></div></div>
          <div className="engine-foot"><span>Private local processing</span><ShieldCheck size={14} /></div>
        </div>
        <div className="sidebar-bottom"><button className="nav-item" onClick={() => navigate('Agent monitoring')}><Settings2 size={17}/><span>System settings</span></button><div className="profile-row"><div className="profile-avatar">MA</div><div><b>Model Arena</b><small>Community edition</small></div><MoreHorizontal size={17}/></div></div>
      </aside>
    </>
  );
}

function Topbar({ page, globalSearch, setGlobalSearch, onMenu, onRefresh }: { page: string; globalSearch: string; setGlobalSearch: (value: string) => void; onMenu: () => void; onRefresh: () => void }) {
  return (
    <header className="topbar">
      <div className="topbar-left"><button className="icon-button mobile-menu" onClick={onMenu}><Menu size={20}/></button><div className="crumb">Workspace <span>/</span> <b>{page}</b></div></div>
      <div className="topbar-actions"><label className="search-box"><Search size={15}/><input value={globalSearch} onChange={(e) => setGlobalSearch(e.target.value)} placeholder="Search experiments..." /><kbd>⌘ K</kbd></label><button className="icon-button" title="Refresh data" onClick={onRefresh}><Activity size={17}/></button><button className="icon-button notification-button" title="Notifications"><Bell size={17}/><i /></button><div className="user-chip"><div className="user-avatar">A</div><span>Workspace</span><ChevronDown size={14}/></div></div>
    </header>
  );
}

function PageHeading({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action?: ReactNode }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}

function StatCard({ label, value, sub, icon: Icon, trend }: { label: string; value: string | number; sub: string; icon: ElementType; trend?: string }) {
  return <div className="stat-card"><div className="stat-top"><span>{label}</span><span className="stat-icon"><Icon size={17}/></span></div><div className="stat-value">{value}</div><div className="stat-bottom"><span>{sub}</span>{trend && <span className="stat-trend"><ArrowUpRight size={13}/>{trend}</span>}</div></div>;
}

function MetricRing({ label, value, caption }: { label: string; value: number | null | undefined; caption: string }) {
  const safeValue = typeof value === 'number' && Number.isFinite(value)
    ? Math.max(0, Math.min(1, value))
    : null;
  const percent = safeValue === null ? null : Math.round(safeValue * 100);
  const radius = 43;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = safeValue === null ? circumference : circumference * (1 - safeValue);
  return <div className="metric-ring-card">
    <div className="metric-ring-visual">
      <svg viewBox="0 0 108 108" role="img" aria-label={`${label}: ${percent === null ? 'no result' : `${percent}%`}`}>
        <circle className="metric-ring-track" cx="54" cy="54" r={radius} />
        <circle className="metric-ring-progress" cx="54" cy="54" r={radius}
          strokeDasharray={circumference} strokeDashoffset={dashOffset} />
      </svg>
      <div className="metric-ring-value">{percent === null ? '—' : `${percent}%`}</div>
    </div>
    <div className="metric-ring-label">{label}</div>
    <div className="metric-ring-caption">{caption}</div>
  </div>;
}

function OverviewPage({ overview, history, evaluation, loading, navigate, latestResult, onDeleteExperiment }: { overview: Overview | null; history: Experiment[]; evaluation: EvaluationSummary | null; loading: boolean; navigate: (page: string) => void; latestResult: TournamentResult | null; onDeleteExperiment: (id: number) => void }) {
  const latest = history[0];
  const preferSessionResult = Boolean(latestResult && (!latest || latestResult.experiment_id >= latest.id));
  const latestLeaderboard = preferSessionResult ? latestResult?.leaderboard ?? [] : latest?.leaderboard ?? latestResult?.leaderboard ?? [];
  const latestWinner = latestLeaderboard.find((row) => row.model_name === (preferSessionResult ? latestResult?.winner : latest?.best_model)) ?? latestLeaderboard[0];
  const latestExperimentId = preferSessionResult ? latestResult?.experiment_id : latest?.id;
  const latestDatasetName = preferSessionResult ? latestResult?.dataset_name : latest?.dataset_name;
  const modelCount = overview?.models_evaluated ?? 0;
  const chartData = [...history].slice(0, 7).reverse().map((item) => ({ run: `#${item.id}`, f1: item.leaderboard?.[0]?.f1_score ?? 0, accuracy: item.leaderboard?.[0]?.accuracy ?? 0 }));
  return <>
    <section className="hero-panel">
      <div className="hero-copy"><div className="hero-kicker"><span className="pulse-dot"/> AUTONOMOUS ML EXPERIMENTATION</div><h1>Put your models<br/><em>to the test.</em></h1><p>One intelligent workspace to explore datasets, orchestrate experiments and discover models that perform.</p><div className="hero-actions"><button className="btn-lime" onClick={() => navigate('New experiment')}><Play size={15} fill="currentColor"/> Start an experiment <ArrowRight size={16}/></button><button className="btn-glass" onClick={() => navigate('Model leaderboard')}>Explore leaderboard</button></div></div>
      <div className="hero-art" aria-hidden="true"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="orbit orbit-three"/><div className="arena-core"><div className="core-grid"/><div className="core-center"><Trophy size={33}/></div></div><div className="orbit-tag tag-top">MODEL / 04 <span>BENCHMARK READY</span></div><div className="orbit-tag tag-bottom"><span className="pulse-dot"/> LOCAL AI ENGINE</div><div className="orbit-node node-a"/><div className="orbit-node node-b"/><div className="orbit-node node-c"/></div>
      <div className="hero-glass hero-glass-top"><div className="glass-label">EXPERIMENTS RUN</div><div className="glass-number">{loading ? '—' : overview?.total_experiments ?? 0}</div><div className="glass-foot">Across your workspace <ArrowUpRight size={13}/></div></div>
      <div className="hero-glass hero-glass-bottom"><div className="glass-label">LATEST CHAMPION</div><div className="glass-winner">{latestWinner?.model_name ?? 'Awaiting first run'}</div><div className="glass-foot">{latestExperimentId ? `Experiment #${latestExperimentId}` : 'Your next run starts here'}</div></div>
      <div className="hero-index">01 <span>/ EXPERIMENT STUDIO</span></div>
    </section>

    <div className="section-intro"><div><div className="eyebrow">WORKSPACE OVERVIEW</div><h2>Your ML command center</h2><p>Actual results from your latest completed tournament, shown as circular performance gauges.</p></div><div className="updated-label"><span className="status-dot"/> Connected to local workspace</div></div>
    <div className="stats-grid">
      <StatCard label="Total experiments" value={loading ? '—' : overview?.total_experiments ?? 0} sub="Saved to experiment memory" icon={FlaskConical}/>
      <StatCard label="Models evaluated" value={loading ? '—' : modelCount} sub="Across completed tournaments" icon={BrainCircuit}/>
      <StatCard label="Agent success rate" value={loading ? '—' : `${evaluation?.success_rate ?? 0}%`} sub={`${evaluation?.successful_executions ?? 0} successful tool calls`} icon={Activity}/>
      <StatCard label="Latest best model" value={loading ? '—' : latestWinner?.model_name ?? overview?.latest_best_model ?? '—'} sub={latestExperimentId ? `From experiment #${latestExperimentId}` : 'No model selected yet'} icon={Trophy}/>
    </div>

    <section className="latest-score-panel">
      <div className="latest-score-heading">
        <div><div className="eyebrow">LATEST EXPERIMENT / LIVE RESULTS</div><h2>{latestDatasetName ? `Performance snapshot — ${latestDatasetName}` : 'Your model performance'}</h2><p>{latestWinner ? `${latestWinner.model_name} · Experiment #${latestExperimentId} · Ranked by weighted F1-score` : 'Run a tournament to see your model scores here. No sample percentages are displayed.'}</p></div>
        <button className="score-panel-action" onClick={() => navigate('New experiment')}><Plus size={15}/> New experiment</button>
      </div>
      {latestWinner ? <div className="metric-ring-grid">
        <MetricRing label="Accuracy" value={latestWinner.accuracy} caption="Correct predictions" />
        <MetricRing label="Precision" value={latestWinner.precision} caption="Positive prediction quality" />
        <MetricRing label="Recall" value={latestWinner.recall} caption="Positive cases found" />
        <MetricRing label="F1-score" value={latestWinner.f1_score} caption="Precision / recall balance" />
      </div> : <div className="score-empty"><Trophy size={23}/><div><b>No tournament results yet</b><span>Start an experiment and the four circular scores will appear on this first page automatically.</span></div><button onClick={() => navigate('New experiment')}>Run first tournament <ArrowRight size={14}/></button></div>}
      {latestWinner && <div className="score-panel-foot"><span><span className="score-live-dot"/> Real metrics from your saved experiment</span><button onClick={() => navigate('Model leaderboard')}>Compare all models <ArrowRight size={14}/></button></div>}
    </section>

    <div className="content-grid overview-grid">
      <section className="panel chart-panel"><div className="panel-head"><div><div className="eyebrow">PERFORMANCE TRACKING</div><h3>Recent experiment quality</h3><p>Best F1-score from each saved run</p></div><button className="subtle-link" onClick={() => navigate('Experiment history')}>View history <ArrowRight size={14}/></button></div>
        {chartData.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData} margin={{ top: 12, right: 12, left: -18, bottom: 0 }}><CartesianGrid stroke="#e8ece8" strokeDasharray="4 5" vertical={false}/><XAxis dataKey="run" tick={{ fill: '#7d8982', fontSize: 11 }} axisLine={false} tickLine={false}/><YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fill: '#7d8982', fontSize: 11 }} axisLine={false} tickLine={false}/><Tooltip formatter={(v) => fmt(Number(v))} contentStyle={{ borderRadius: 12, border: '1px solid #e5eae4', boxShadow: '0 8px 28px #17251a12' }}/><Line type="monotone" dataKey="f1" name="Best F1-score" stroke="#718A40" strokeWidth={3} dot={{ r: 4, fill: '#718A40', strokeWidth: 0 }} activeDot={{ r: 6 }}/></LineChart></ResponsiveContainer></div> : <EmptyState icon={BarChart3} title="No experiment data yet" text="Run your first tournament to see model performance trends here." action={() => navigate('New experiment')} />}
      </section>
      <section className="panel champion-panel"><div className="panel-head"><div><div className="eyebrow">LATEST TOURNAMENT</div><h3>Model leaderboard</h3><p>{latestDatasetName ?? 'Your model rankings will appear here'}</p></div><Trophy className="champion-trophy" size={21}/></div>
        {latestLeaderboard.length ? <div className="mini-leaderboard">{latestLeaderboard.slice(0, 4).map((model, index) => <div className={`mini-rank ${index === 0 ? 'rank-winner' : ''}`} key={model.model_name}><span className="rank-number">{String(index + 1).padStart(2, '0')}</span><span className="rank-name">{model.model_name}</span><span className="rank-score">{fmt(model.f1_score)}</span>{index === 0 && <Trophy size={14}/>}</div>)}</div> : <EmptyState icon={Trophy} title="The arena is waiting" text="Your first model tournament will create a leaderboard." action={() => navigate('New experiment')} />}
        <button className="panel-footer-link" onClick={() => navigate('Model leaderboard')}>Open full leaderboard <ArrowRight size={14}/></button>
      </section>
    </div>

    <section className="panel recent-panel"><div className="panel-head"><div><div className="eyebrow">YOUR WORKSPACE</div><h3>Recent experiments</h3><p>Previously saved model tournaments</p></div><button className="btn-outline" onClick={() => navigate('New experiment')}><Plus size={15}/> New run</button></div>
      {history.length ? <ExperimentTable experiments={history.slice(0, 5)} onDelete={onDeleteExperiment} /> : <EmptyState icon={FlaskConical} title="Nothing in the arena yet" text="Upload a dataset and run your first ML tournament." action={() => navigate('New experiment')} />}
    </section>
  </>;
}

function EmptyState({ icon: Icon, title, text, action }: { icon: ElementType; title: string; text: string; action?: () => void }) {
  return <div className="empty-state"><div className="empty-icon"><Icon size={22}/></div><b>{title}</b><p>{text}</p>{action && <button className="subtle-link" onClick={action}>Get started <ArrowRight size={14}/></button>}</div>;
}

function ExperimentTable({ experiments, onDelete }: { experiments: Experiment[]; onDelete?: (id: number) => void }) {
  return <div className="table-scroll"><table className="data-table"><thead><tr><th>RUN</th><th>DATASET</th><th>TARGET</th><th>TOP MODEL</th><th>F1-SCORE</th><th>DATE</th>{onDelete && <th>ACTION</th>}</tr></thead><tbody>{experiments.map((e) => <tr key={e.id}><td><span className="run-id">#{e.id}</span></td><td className="strong-cell">{e.dataset_name}</td><td>{e.target_column}</td><td>{e.best_model}</td><td><span className="score-pill">{e.leaderboard?.[0] ? fmt(e.leaderboard[0].f1_score) : '?'}</span></td><td>{new Date(e.created_at).toLocaleString()}</td>{onDelete && <td><button className="icon-button" title={`Delete experiment #${e.id}`} aria-label={`Delete experiment #${e.id}`} onClick={() => onDelete(e.id)}><Trash2 size={15}/></button></td>}</tr>)}</tbody></table></div>;
}

function NewExperimentPage({ onCompleted }: { onCompleted: (result: TournamentResult) => void }) {
  const [upload, setUpload] = useState<DatasetUpload | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [target, setTarget] = useState('');
  const [excluded, setExcluded] = useState<string[]>([]);
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [result, setResult] = useState<TournamentResult | null>(null);
  const [busy, setBusy] = useState<'upload' | 'inspect' | 'run' | ''>('');
  const [error, setError] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (selected: File | undefined) => {
    if (!selected) return;
    setFile(selected); setError(''); setInspection(null); setResult(null); setBusy('upload');
    try {
      const data = await api.upload(selected);
      setUpload(data);
      const targetGuess = data.columns.find((c) => ['target', 'label', 'class', 'churn', 'outcome'].includes(c.toLowerCase())) || data.columns[data.columns.length - 1];
      setTarget(targetGuess || '');
      setExcluded(data.columns.filter((c) => c.toLowerCase() === 'id' || c.toLowerCase().endsWith('_id')));
    } catch (err) { setError(err instanceof Error ? err.message : 'Dataset upload failed.'); }
    finally { setBusy(''); }
  };

  const toggleExcluded = (column: string) => setExcluded((old) => old.includes(column) ? old.filter((c) => c !== column) : [...old, column]);

  const inspect = async () => {
    if (!upload || !target) return;
    setBusy('inspect'); setError('');
    try { const response = await api.inspect(upload.dataset_path, target); setInspection(response.report); }
    catch (err) { setError(err instanceof Error ? err.message : 'Inspection failed.'); }
    finally { setBusy(''); }
  };

  const run = async () => {
    if (!upload || !target) return;
    setBusy('run'); setError(''); setResult(null);
    try {
      const response = await api.runTournament({ dataset_path: upload.dataset_path, target_column: target, drop_columns: excluded });
      setResult(response); onCompleted(response);
    } catch (err) { setError(err instanceof Error ? err.message : 'Tournament failed.'); }
    finally { setBusy(''); }
  };

  return <>
    <PageHeading eyebrow="EXPERIMENT STUDIO / NEW RUN" title="Create an experiment" description="Bring a dataset into the arena. Configure your target, inspect data quality and launch a model tournament." />
    <div className="experiment-layout">
      <section className="panel experiment-main"><div className="step-heading"><span className="step-index">01</span><div><h3>Choose your dataset</h3><p>Upload a CSV file from your computer. Processing stays local.</p></div></div>
        <div className={`upload-zone ${upload ? 'upload-complete' : ''}`} onClick={() => inputRef.current?.click()} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); void handleFile(e.dataTransfer.files?.[0]); }} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === 'Enter') inputRef.current?.click(); }}><input ref={inputRef} type="file" accept=".csv,text/csv" onChange={(e) => void handleFile(e.target.files?.[0])} hidden/>{busy === 'upload' ? <Loader2 className="spin" size={25}/> : <div className="upload-icon"><CloudUpload size={25}/></div>}<b>{upload ? upload.filename : 'Drop your CSV file here'}</b><span>{upload ? `${upload.rows.toLocaleString()} rows · ${upload.columns.length} columns detected` : 'or browse files from your computer'}</span><small>CSV format · Recommended under 25 MB</small></div>
        {upload && <div className="dataset-ready"><div className="file-icon"><FileSpreadsheet size={19}/></div><div className="file-meta"><b>{upload.filename}</b><small>{upload.rows.toLocaleString()} rows detected · {upload.columns.length} columns</small></div><CheckCircle2 size={18} className="success-icon"/><button className="icon-button" onClick={() => { setUpload(null); setFile(null); setInspection(null); setResult(null); }}><X size={15}/></button></div>}
        {upload && <><div className="step-divider"/><div className="step-heading"><span className="step-index">02</span><div><h3>Configure your experiment</h3><p>Tell the system what you want to predict and which columns to ignore.</p></div></div><div className="form-grid"><label className="field"><span>Target column <i>Required</i></span><select value={target} onChange={(e) => setTarget(e.target.value)}>{upload.columns.map((column) => <option key={column} value={column}>{column}</option>)}</select><small>The column your models will learn to predict.</small></label><div className="field"><span>Columns to exclude <i>Optional</i></span><div className="check-list">{upload.columns.filter((c) => c !== target).map((column) => <label className="check-item" key={column}><input type="checkbox" checked={excluded.includes(column)} onChange={() => toggleExcluded(column)}/><span>{column}</span></label>)}</div><small>IDs and leakage-prone columns should be excluded.</small></div></div><div className="experiment-actions"><button className="btn-secondary" onClick={() => void inspect()} disabled={busy !== '' || !target}>{busy === 'inspect' ? <Loader2 className="spin" size={16}/> : <ListFilter size={16}/>} Inspect dataset</button><button className="btn-primary" onClick={() => void run()} disabled={busy !== '' || !target}>{busy === 'run' ? <Loader2 className="spin" size={16}/> : <Play size={16} fill="currentColor"/>} {busy === 'run' ? 'Running tournament…' : 'Launch model tournament'} <ArrowRight size={16}/></button></div></>}
        {error && <div className="alert alert-error"><X size={16}/>{error}</div>}
      </section>
      <aside className="panel experiment-aside"><div className="eyebrow">EXPERIMENT GUIDE</div><h3>From raw data<br/>to model insight.</h3><p>Model Arena coordinates data inspection, preprocessing, training and evaluation in one repeatable workflow.</p><div className="guide-step"><span>01</span><div><b>Inspect</b><small>Understand rows, features and data quality.</small></div></div><div className="guide-step"><span>02</span><div><b>Train</b><small>Benchmark four baseline classification models.</small></div></div><div className="guide-step"><span>03</span><div><b>Compare</b><small>Review metrics and identify a candidate model.</small></div></div><div className="guide-note"><ShieldCheck size={17}/><span>Your dataset is processed by your local Python backend.</span></div></aside>
    </div>
    {inspection && <section className="panel result-panel"><div className="panel-head"><div><div className="eyebrow">DATA QUALITY REPORT</div><h3>Dataset inspection</h3></div><span className="status-badge complete"><Check size={13}/> Inspected</span></div><div className="mini-stats"><MiniStat label="Rows" value={inspection.rows}/><MiniStat label="Columns" value={inspection.columns}/><MiniStat label="Duplicate rows" value={inspection.duplicate_rows}/><MiniStat label="Missing columns" value={Object.keys(inspection.missing_values).length}/></div>{inspection.warnings.length > 0 && <div className="warning-list">{inspection.warnings.map((w) => <div key={w}><Zap size={14}/>{w}</div>)}</div>}</section>}
    {result && <section className="panel result-panel"><div className="panel-head"><div><div className="eyebrow">TOURNAMENT COMPLETE · RUN #{result.experiment_id}</div><h3>{result.winner} is the leading candidate</h3><p>Ranked by weighted F1-score on the held-out test split.</p></div><span className="status-badge complete"><Check size={13}/> Completed</span></div><LeaderboardTable rows={result.leaderboard}/></section>}
  </>;
}

function MiniStat({ label, value }: { label: string; value: number }) { return <div className="mini-stat"><span>{label}</span><b>{value.toLocaleString()}</b></div>; }

function LeaderboardTable({ rows }: { rows: LeaderboardRow[] }) {
  return <div className="table-scroll"><table className="data-table"><thead><tr><th>RANK</th><th>MODEL</th><th>ACCURACY</th><th>PRECISION</th><th>RECALL</th><th>F1-SCORE</th><th>TIME</th></tr></thead><tbody>{rows.map((row, index) => <tr key={row.model_name}><td><span className={`rank-badge ${index === 0 ? 'first' : ''}`}>{index + 1}</span></td><td className="strong-cell">{row.model_name}</td><td>{fmt(row.accuracy)}</td><td>{fmt(row.precision)}</td><td>{fmt(row.recall)}</td><td><span className="score-pill">{fmt(row.f1_score)}</span></td><td>{row.training_time?.toFixed(3) ?? '—'}s</td></tr>)}</tbody></table></div>;
}

function LeaderboardPage({ history, latestResult }: { history: Experiment[]; latestResult: TournamentResult | null }) {
  const [selectedId, setSelectedId] = useState<number | 'latest'>('latest');
  const selected = selectedId === 'latest' ? history[0] : history.find((item) => item.id === selectedId);
  const rows = selected?.leaderboard ?? (selectedId === 'latest' ? latestResult?.leaderboard : undefined) ?? [];
  return <><PageHeading eyebrow="MODEL ARENA / RANKINGS" title="The leaderboard" description="Compare model performance across completed experiments. Rankings use weighted F1-score." action={<span className="status-badge"><Trophy size={13}/> Tournament rankings</span>}/><section className="panel"><div className="panel-head"><div><h3>Model standings</h3><p>Choose an experiment to review its benchmark results.</p></div><select className="compact-select" value={selectedId} onChange={(e) => setSelectedId(e.target.value === 'latest' ? 'latest' : Number(e.target.value))}><option value="latest">Latest experiment</option>{history.map((item) => <option key={item.id} value={item.id}>Run #{item.id} · {item.dataset_name}</option>)}</select></div>{rows.length ? <><LeaderboardTable rows={rows}/><div className="leaderboard-charts"><div className="chart-card"><div className="eyebrow">F1-SCORE COMPARISON</div><h3>Model performance</h3><div className="chart-wrap small"><ResponsiveContainer width="100%" height="100%"><BarChart data={rows} layout="vertical" margin={{ left: 16, right: 14 }}><CartesianGrid stroke="#e8ece8" strokeDasharray="3 4" horizontal={false}/><XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 10, fill: '#7d8982' }} axisLine={false} tickLine={false}/><YAxis type="category" dataKey="model_name" width={142} tick={{ fontSize: 10, fill: '#647169' }} axisLine={false} tickLine={false}/><Tooltip formatter={(v) => fmt(Number(v))}/><Bar dataKey="f1_score" radius={[0, 6, 6, 0]}>{rows.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]}/>)}</Bar></BarChart></ResponsiveContainer></div></div><div className="chart-card chart-note"><div className="note-icon"><Sparkles size={19}/></div><div className="eyebrow">HOW TO READ THIS</div><h3>Compare beyond accuracy.</h3><p>Use precision and recall alongside F1-score. A model with the highest accuracy is not always the best choice, especially when target classes are imbalanced.</p></div></div></> : <EmptyState icon={Trophy} title="No tournament results yet" text="Run a model tournament to populate the leaderboard."/>}</section></>;
}

function DatasetExplorerPage() {
  const [upload, setUpload] = useState<DatasetUpload | null>(null);
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [target, setTarget] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const choose = async (file?: File) => { if (!file) return; setBusy(true); setError(''); setInspection(null); try { const result = await api.upload(file); setUpload(result); setTarget(result.columns[result.columns.length - 1] || ''); } catch (e) { setError(e instanceof Error ? e.message : 'Upload failed'); } finally { setBusy(false); } };
  const inspect = async () => { if (!upload || !target) return; setBusy(true); setError(''); try { const r = await api.inspect(upload.dataset_path, target); setInspection(r.report); } catch (e) { setError(e instanceof Error ? e.message : 'Inspection failed'); } finally { setBusy(false); } };
  return <><PageHeading eyebrow="DATA WORKSPACE" title="Dataset explorer" description="Preview a tabular dataset and inspect its structure, completeness and target distribution."/><div className="panel explorer-panel"><div className="upload-zone compact-upload" onClick={() => document.getElementById('explorer-file')?.click()}><input id="explorer-file" type="file" accept=".csv" hidden onChange={(e) => void choose(e.target.files?.[0])}/>{busy ? <Loader2 className="spin"/> : <CloudUpload size={25}/>}<b>{upload?.filename ?? 'Upload a CSV to explore'}</b><span>{upload ? `${upload.rows} rows · ${upload.columns.length} columns` : 'Choose a local CSV file'}</span></div>{upload && <><label className="field target-field"><span>Target column</span><select value={target} onChange={(e) => setTarget(e.target.value)}>{upload.columns.map((c) => <option key={c}>{c}</option>)}</select></label><button className="btn-primary" onClick={() => void inspect()} disabled={busy}>Inspect dataset <ArrowRight size={15}/></button><h3 className="subsection-title">Data preview</h3><div className="table-scroll"><table className="data-table"><thead><tr>{upload.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead><tbody>{upload.preview.slice(0, 6).map((row, i) => <tr key={i}>{upload.columns.map((c) => <td key={c}>{String(row[c] ?? '—')}</td>)}</tr>)}</tbody></table></div></>}{error && <div className="alert alert-error">{error}</div>}</div>{inspection && <section className="panel result-panel"><div className="panel-head"><div><div className="eyebrow">INSPECTION SUMMARY</div><h3>Dataset health</h3></div></div><div className="mini-stats"><MiniStat label="Rows" value={inspection.rows}/><MiniStat label="Columns" value={inspection.columns}/><MiniStat label="Duplicates" value={inspection.duplicate_rows}/><MiniStat label="Columns with missing values" value={Object.keys(inspection.missing_values).length}/></div><div className="content-grid"><div><h4>Numeric columns</h4><div className="tag-list">{inspection.numeric_columns.map((c) => <span key={c}>{c}</span>)}</div></div><div><h4>Categorical columns</h4><div className="tag-list">{inspection.categorical_columns.map((c) => <span key={c}>{c}</span>)}</div></div></div>{Object.entries(inspection.missing_values).length > 0 && <><h4>Missing values</h4><div className="tag-list">{Object.entries(inspection.missing_values).map(([c, v]) => <span key={c}>{c}: {v.count} ({v.percentage}%)</span>)}</div></>}{Object.keys(inspection.target_distribution).length > 0 && <div className="chart-card"><h3>Target distribution · {target}</h3><div className="chart-wrap small"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={Object.entries(inspection.target_distribution).map(([name, value]) => ({ name, value }))} dataKey="value" nameKey="name" innerRadius={54} outerRadius={86} paddingAngle={4}>{Object.keys(inspection.target_distribution).map((key, i) => <Cell key={key} fill={COLORS[i % COLORS.length]}/>)}</Pie><Tooltip/><Legend/></PieChart></ResponsiveContainer></div></div>}</section>}</>;
}

function HistoryPage({ history, search, onDeleteExperiment, onClearHistory }: { history: Experiment[]; search: string; onDeleteExperiment: (id: number) => void; onClearHistory: () => void }) {
  const filtered = useMemo(() => history.filter((item) => `${item.dataset_name} ${item.best_model} ${item.target_column} ${item.id}`.toLowerCase().includes(search.toLowerCase())), [history, search]);
  return <><PageHeading eyebrow="WORKSPACE / MEMORY" title="Experiment history" description="Every completed tournament is stored locally, ready to review and compare."/><section className="panel"><div className="panel-head"><div><h3>Saved runs</h3><p>{filtered.length} experiment{filtered.length === 1 ? '' : 's'} in your local memory</p></div><div style={{display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap'}}><span className="status-badge"><Database size={13}/> SQLite memory</span>{history.length > 0 && <button className="btn-outline" onClick={onClearHistory}><Trash2 size={15}/> Clear All Recent</button>}</div></div>{filtered.length ? <ExperimentTable experiments={filtered} onDelete={onDeleteExperiment}/> : <EmptyState icon={History} title="No matching experiments" text="Try another search or run a new tournament."/>}</section></>;
}

function MonitoringPage({ events, summary }: { events: EvaluationEvent[]; summary: EvaluationSummary | null }) {
  const data = summary ?? { total_executions: 0, successful_executions: 0, failed_executions: 0, success_rate: 0 };
  return <><PageHeading eyebrow="SYSTEM / OBSERVABILITY" title="Agent monitoring" description="Inspect tool execution history, success rate and failure details from the local agent."/><div className="stats-grid three-stats"><StatCard label="Tool executions" value={data.total_executions} sub="Recorded events" icon={Activity}/><StatCard label="Successful runs" value={data.successful_executions} sub="Completed without error" icon={CheckCircle2}/><StatCard label="Failed runs" value={data.failed_executions} sub="Review details below" icon={Zap}/></div><section className="panel"><div className="panel-head"><div><h3>Execution log</h3><p>Most recent agent and tool events</p></div><span className="status-badge"><span className="status-dot"/> Live local log</span></div>{events.length ? <div className="table-scroll"><table className="data-table"><thead><tr><th>TOOL</th><th>STATUS</th><th>DURATION</th><th>REQUEST</th><th>TIMESTAMP</th></tr></thead><tbody>{events.map((event, i) => <tr key={`${event.timestamp}-${i}`}><td className="strong-cell">{event.selected_tool}</td><td><span className={`status-badge ${event.status === 'success' ? 'complete' : 'failed'}`}>{event.status}</span></td><td>{event.duration_ms.toFixed(1)} ms</td><td className="request-cell" title={event.error || event.request_summary}>{event.error || event.request_summary || '—'}</td><td>{new Date(event.timestamp).toLocaleString()}</td></tr>)}</tbody></table></div> : <EmptyState icon={Activity} title="No agent activity yet" text="Run an agent-driven inspection or tournament to populate this log."/>}</section></>;
}

function ReportsPage({ reports, onRefresh }: { reports: ReportFile[]; onRefresh: () => void }) {
  return <><PageHeading eyebrow="OUTPUTS / EXPORTS" title="Reports & exports" description="Download the Markdown and JSON artifacts generated by your experiments." action={<button className="btn-outline" onClick={onRefresh}><Activity size={15}/> Refresh</button>}/><section className="panel"><div className="panel-head"><div><h3>Generated files</h3><p>Stored in outputs/reports on this machine</p></div><span className="status-badge"><FileBarChart2 size={13}/>{reports.length} files</span></div>{reports.length ? <div className="report-grid">{reports.map((report) => <div className="report-card" key={report.name}><div className="report-file-icon"><FileBarChart2 size={20}/></div><div className="report-info"><b>{report.name}</b><small>{(report.size / 1024).toFixed(1)} KB · {new Date(report.modified_at).toLocaleString()}</small></div><a className="icon-button download-button" href={report.download_url} title="Download report"><Download size={17}/></a></div>)}</div> : <EmptyState icon={FileBarChart2} title="No reports generated yet" text="Complete a tournament to generate experiment reports."/>}</section></>;
}

export default App;
