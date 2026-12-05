import { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Imports } from './imports';
import { Jobs } from './jobs';
import { Preview } from './preview';
import './styles.css';

type Project = { id: string; name: string };
type Run = {
  id: string; href: string; identity: string; project: string;
  stage: string | null; name: string; kind: string; state: string; updated_at: string;
};
type Artifact = { id: string; name: string; href: string; size_bytes: number };
type Trial = { name?: string; lr0?: number; map50_95?: number; remove_motion_blur?: boolean; rejected?: boolean };
type Recipe = { mode: string; name: string | null; auto_tune: boolean; trials: Trial[]; selected: Trial | null };
type Training = { task?: string; dataset?: string; checkpoint?: string; epochs?: number; batch?: number;
  imgsz?: number; seed?: number; epoch?: number; map50?: number; map50_95?: number };
type Detail = Run & { phase: string | null; error: string | null; exit_code: number | null; artifacts: Artifact[];
  can_stop: boolean; can_resume: boolean; recipe: Recipe | null; training?: Training | null };
type Operation = { id: string; state: 'preparing' | 'submitted' | 'failed'; error?: string };
type RunPage = { items: Run[]; total: number };
type LogPage = { text: string; available: boolean; next_cursor: string | null; has_more: boolean; reset: boolean };

const API = '/api/v1';
const PAGE_SIZE = 30;
const ACTIVE = ['starting', 'running', 'stopping'];
const STATES: Record<string, string> = {
  starting: 'Memulai', running: 'Berjalan', stopping: 'Stop diminta',
  completed: 'Selesai', interrupted: 'Terhenti', failed: 'Gagal', unknown: 'Tidak diketahui',
};
const KINDS: Record<string, string> = { training: 'Training', reformat: 'Reformat', detection: 'Detect', unknown: 'Tidak diketahui' };
const dateFormat = new Intl.DateTimeFormat('id-ID', { dateStyle: 'medium', timeStyle: 'short' });
const numberFormat = new Intl.NumberFormat('id-ID');
const metricFormat = new Intl.NumberFormat('id-ID', { maximumFractionDigits: 3 });
const relativeFormat = new Intl.RelativeTimeFormat('id-ID', { numeric: 'auto', style: 'short' });
const glyphs = {
  history: 'M3 12a9 9 0 1 1 2.64 6.36M3 4v8h8m1-5v5l3 2',
  dataset: 'M3 6h8l2 2h8v12H3z',
  recipe: 'M4 7h3m4 0h9M4 17h9m4 0h3M9 5v4m6 6v4',
  model: 'M20 8a8 8 0 1 0 0 8m0-13v5h-5m-4 2h.01m-3 3h6',
  focus: 'M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5m-6-4a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  launch: 'm8 5 12 7-12 7z',
  reload: 'M20 8a8 8 0 1 0 0 8M20 3v5h-5',
  download: 'M12 3v12m-4-4 4 4 4-4M5 17v4h14v-4',
  stop: 'M17 7H7v10h10z M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  complete: 'm8 12 3 3 5-6 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  alert: 'M12 8v4m0 4h.01 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  terminal: 'm4 6 6 6-6 6m9 0h7',
  search: 'M21 21l-5-5m2-5a7 7 0 1 1-14 0 7 7 0 1 1 14 0',
};

function Glyph({ name }: { name: keyof typeof glyphs }) {
  return <svg className="workspace-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={glyphs[name]} /></svg>;
}

class ApiError extends Error {
  constructor(readonly status: number) { super(String(status)); }
}

async function read<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(API + path, { signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]) });
  if (!response.ok) throw new ApiError(response.status);
  return response.json();
}

function Status({ state }: { state: string }) {
  const icon = state === 'completed' ? 'complete' : state === 'running' || state === 'starting' ? 'reload'
    : state === 'stopping' || state === 'interrupted' ? 'stop' : 'alert';
  return <span className="status" data-state={state}><Glyph name={icon} />{STATES[state] ?? STATES.unknown}</span>;
}

function Timestamp({ value, relative = false }: { value: string; relative?: boolean }) {
  const date = new Date(value);
  const formatted = dateFormat.format(date);
  const elapsed = Math.max(0, Math.floor((Date.now() - date.getTime()) / 1000));
  const label = elapsed < 60 ? relativeFormat.format(-elapsed, 'second')
    : elapsed < 3600 ? relativeFormat.format(-Math.floor(elapsed / 60), 'minute')
    : elapsed < 86400 ? relativeFormat.format(-Math.floor(elapsed / 3600), 'hour')
    : elapsed < 604800 ? relativeFormat.format(-Math.floor(elapsed / 86400), 'day') : formatted;
  return <time dateTime={value} title={formatted}>{relative ? label : formatted}</time>;
}

function Connection({ stale }: { stale: boolean }) {
  return <p className="notice warning" role="alert">
    Koneksi ke server gagal. {stale ? 'Data terakhir masih ditampilkan. ' : ''}Gunakan Coba lagi untuk memuat data.
  </p>;
}

function History() {
  const params = new URLSearchParams(location.search);
  const project = params.get('project') ?? '';
  const requestedState = params.get('state') ?? '';
  const state = Object.hasOwn(STATES, requestedState) ? requestedState : '';
  const requestedOffset = Number(params.get('offset'));
  const offset = Number.isSafeInteger(requestedOffset) ? Math.max(0, requestedOffset) : 0;
  const [projects, setProjects] = useState<Project[]>([]);
  const [page, setPage] = useState<RunPage>();
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const query = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
  if (project) query.set('project', project);
  if (state) query.set('state', state);
  const path = '/runs?' + query;

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: ReturnType<typeof setTimeout>;
    async function update(manual: boolean) {
      try {
        if (manual || !document.hidden) {
          const [items, runs] = await Promise.all([read<Project[]>('/projects', signal), read<RunPage>(path, signal)]);
          if (signal.aborted) return;
          setProjects(items);
          setPage(runs);
          setError(false);
        }
      } catch {
        if (!signal.aborted) setError(true);
      } finally {
        if (!signal.aborted) timer = setTimeout(() => void update(false), 5000);
      }
    }
    void update(true);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [attempt, path]);

  function pageLink(nextOffset: number) {
    const next = new URLSearchParams();
    if (project) next.set('project', project);
    if (state) next.set('state', state);
    if (nextOffset) next.set('offset', String(nextOffset));
    return next.size ? '/?' + next : '/';
  }

  return <>
    <header className="page-heading history-heading">
      <div><h1>Riwayat run</h1><p>Pantau seluruh job training, Detect, dan utility Reformat pada worker on-prem.</p></div>
      <div className="workspace-actions">
        <button className="workspace-button history-refresh" type="button" onClick={() => setAttempt(attempt + 1)}>
          <Glyph name="reload" /><span>{error ? 'Coba lagi' : 'Muat ulang'}</span>
        </button>
        <a className="workspace-button primary-button" href={'/jobs' + (project ? '?' + new URLSearchParams({ project }) : '')}>
          <Glyph name="launch" /> Jalankan job
        </a>
      </div>
    </header>
    {error && <Connection stale={!!page} />}
    <div className="history-toolbar">
      <form action="/">
        <div className="history-filter"><label htmlFor="history-project">Proyek</label>
          <select id="history-project" name="project" defaultValue={project}>
            <option value="">Semua proyek</option>
            {project && !projects.some(item => item.id === project) && <option value={project}>{project}</option>}
            {projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </div>
        <div className="history-filter"><label htmlFor="history-state">Status</label>
          <select id="history-state" name="state" defaultValue={state}>
            <option value="">Semua status</option>
            {Object.entries(STATES).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </div>
        <button type="submit">Terapkan</button>
      </form>
      {!error && page && <p>Diperbarui otomatis setiap 5 dtk</p>}
    </div>
    <section className="panel history-panel" aria-labelledby="run-list">
      <h2 className="visually-hidden" id="run-list">Daftar run</h2>
      {!page && !error && <p className="empty" role="status">Memuat riwayat run…</p>}
      {page && page.items.length === 0 && <p className="empty">
        {page.total > 0 ? 'Halaman ini kosong.' : state ? 'Tidak ada run untuk filter ini.' : project
          ? projects.some(item => item.id === project) ? 'Proyek ini belum memiliki run.' : 'Tidak ada run untuk filter proyek ini.'
          : 'Belum ada run di penyimpanan ini.'}
      </p>}
      {page && page.items.length > 0 && <div className="table-scroll">
        <table role="table" aria-labelledby="run-list">
          <thead role="rowgroup"><tr role="row"><th scope="col" role="columnheader">Run</th><th scope="col" role="columnheader">Proyek / Stage</th><th scope="col" role="columnheader">Jenis job</th><th scope="col" role="columnheader">Status</th><th scope="col" role="columnheader">Diperbarui</th></tr></thead>
          <tbody role="rowgroup">{page.items.map(run => <tr role="row" key={run.id}>
            <th scope="row" role="rowheader"><a className="run-link" href={run.href + location.search}>
              {run.identity}
            </a></th>
            <td role="cell" className="run-project">{run.project}{run.stage ? ' · ' + run.stage : ''}</td>
            <td role="cell" className="run-kind">{KINDS[run.kind]}</td><td role="cell" className="run-state"><Status state={run.state} /></td>
            <td role="cell" className="run-updated"><Timestamp value={run.updated_at} relative /></td>
          </tr>)}</tbody>
        </table>
      </div>}
      {page && (page.items.length > 0 || offset > 0) && <nav aria-label="Halaman riwayat" className="pagination">
        {offset > 0 && <a href={pageLink(Math.max(0, offset - PAGE_SIZE))}>Sebelumnya</a>}
        {page.items.length > 0 && <span>{offset + 1}–{offset + page.items.length} dari {page.total}</span>}
        {offset + PAGE_SIZE < page.total && <a href={pageLink(offset + PAGE_SIZE)}>Berikutnya</a>}
      </nav>}
    </section>
  </>;
}

function RunView({ id }: { id: string }) {
  const [run, setRun] = useState<Detail>();
  const [log, setLog] = useState('');
  const [available, setAvailable] = useState<boolean>();
  const [historyMore, setHistoryMore] = useState(false);
  const [rotated, setRotated] = useState(false);
  const [error, setError] = useState<false | 'missing' | 'connection'>(false);
  const [attempt, setAttempt] = useState(0);
  const [confirmStop, setConfirmStop] = useState(false);
  const [jobAction, setJobAction] = useState<false | 'stop' | 'resume'>(false);
  const [jobMessage, setJobMessage] = useState('');
  const [jobError, setJobError] = useState('');
  const resumeKey = useRef<string | undefined>(undefined);
  const stopTrigger = useRef<HTMLButtonElement>(null);
  const cancelStop = useRef<HTMLButtonElement>(null);
  const scroll = useRef<HTMLPreElement>(null);
  const tail = useRef(false);
  const jumpToEnd = useRef(false);
  const cursor = useRef<string | null>(null);
  const path = '/runs/' + encodeURIComponent(id);
  const training = run?.training;
  const activeTraining = run?.kind === 'training' && ACTIVE.includes(run.state);
  const progress = training?.epoch && training.epochs && training.epochs > 0
    ? Math.min(100, Math.round(training.epoch / training.epochs * 100)) : undefined;
  const hasMetrics = training?.map50 !== undefined || training?.map50_95 !== undefined;
  const canDetect = run?.state === 'completed' && run.kind === 'training' && training?.task !== 'segment'
    && run.artifacts.some(asset => asset.id === 'best');

  useEffect(() => { if (confirmStop) cancelStop.current?.focus(); }, [confirmStop]);

  async function control(action: 'stop' | 'resume') {
    if (jobAction) return;
    setJobAction(action);
    setJobError('');
    setJobMessage('');
    try {
      if (action === 'resume') resumeKey.current ??= crypto.randomUUID();
      const response = await fetch(API + path + '/' + action, {
        method: 'POST', headers: resumeKey.current && action === 'resume' ? { 'Idempotency-Key': resumeKey.current } : {},
        signal: AbortSignal.timeout(12000),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Aksi gagal. Coba kembali.');
      setConfirmStop(false);
      if (action === 'stop') {
        setJobMessage('Stop diminta. Menunggu checkpoint.');
        setAttempt(current => current + 1);
        return;
      }
      let operation = body as Operation;
      const deadline = Date.now() + 45000;
      while (operation.state === 'preparing' && Date.now() < deadline) {
        await new Promise(resolve => setTimeout(resolve, 700));
        operation = await read<Operation>('/operations/' + encodeURIComponent(operation.id), AbortSignal.timeout(8000));
      }
      if (operation.state !== 'preparing') resumeKey.current = undefined;
      if (operation.state === 'failed') throw new Error(operation.error || 'Run tidak dapat dilanjutkan.');
      setJobMessage(operation.state === 'preparing' ? 'Permintaan masih diproses. Muat ulang status run untuk memeriksa.' : 'Run dijadwalkan kembali.');
      setAttempt(current => current + 1);
    } catch (failure) {
      setJobError(failure instanceof Error && !(failure instanceof ApiError) && !(failure instanceof DOMException)
        ? failure.message : 'Status aksi belum diterima. Coba kembali.');
      setAttempt(current => current + 1);
    } finally {
      setJobAction(false);
    }
  }

  useEffect(() => {
    if (jumpToEnd.current && scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
    jumpToEnd.current = false;
  }, [log]);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: ReturnType<typeof setTimeout>;

    async function update(manual: boolean) {
      if (document.hidden && !manual) {
        timer = setTimeout(() => void update(false), 2000);
        return;
      }
      try {
        const detail = await read<Detail>(path, signal);
        if (signal.aborted) return;
        setRun(detail);
        document.title = detail.identity + ' · YOLO Pipeline';
        const active = ACTIVE.includes(detail.state);
        const latest = tail.current || (active && cursor.current === null);
        const query = latest ? '?tail=true' : cursor.current ? '?' + new URLSearchParams({ cursor: cursor.current }) : '';
        const chunk = await read<LogPage>(path + '/log' + query, signal);
        if (signal.aborted) return;
        tail.current = false;
        jumpToEnd.current = latest;
        cursor.current = chunk.next_cursor;
        setAvailable(chunk.available);
        setHistoryMore(chunk.has_more);
        if (chunk.reset) setRotated(true);
        setLog(previous => chunk.reset || latest ? chunk.text : previous + chunk.text);
        setError(false);
        if (active) timer = setTimeout(() => void update(false), 2000);
      } catch (failure) {
        if (signal.aborted) return;
        const missing = failure instanceof ApiError && failure.status === 404;
        if (missing) setRun(undefined);
        setError(missing ? 'missing' : 'connection');
        if (!missing) timer = setTimeout(() => void update(false), 4000);
      }
    }
    void update(true);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [attempt, path]);

  return <>
    <header className="detail-heading">
      <nav className="breadcrumb" aria-label="Lokasi halaman"><a href={'/' + location.search}>← Riwayat run</a>
        {run && <span className="breadcrumb-identity"><span aria-hidden="true">/ </span>{run.identity}</span>}
      </nav>
      <div className="page-heading">
        <div>
          <div className="detail-identity">
            <h1 className="identity">{run?.identity ?? 'Detail run'}</h1>
            {run && <span aria-live="polite"><Status state={run.state} /></span>}
          </div>
          {run && <p>{KINDS[run.kind]}{training?.task ? ' (' + training.task + ')' : ''}
            {run.phase && <> · Fase worker <strong>{run.phase}</strong></>}
            {' · '}Diperbarui <Timestamp value={run.updated_at} relative /></p>}
        </div>
        <div className="workspace-actions">
          <button className="workspace-button" type="button" onClick={() => setAttempt(attempt + 1)}><Glyph name="reload" />{error ? 'Coba lagi' : 'Muat ulang'}</button>
          {run?.can_stop && <button type="button" ref={stopTrigger} className="workspace-button stop-button"
            aria-expanded={confirmStop} disabled={!!jobAction}
            onClick={() => setConfirmStop(true)}><Glyph name="stop" /> Stop setelah checkpoint</button>}
          {run?.can_resume && <button type="button" className="workspace-button primary-button" disabled={!!jobAction}
            onClick={() => void control('resume')}><Glyph name="launch" /> Lanjutkan run</button>}
          {canDetect && <a className="workspace-button primary-button" href={'/jobs?' + new URLSearchParams({
            mode: 'detect', project: run.project, checkpoint_run: run.identity,
          })}><Glyph name="search" /> Gunakan di Detect</a>}
        </div>
      </div>
    </header>
    {confirmStop && <div className="action-confirm notice warning">
      <p>Training berhenti setelah checkpoint berikutnya tersimpan.</p>
      <div className="workspace-actions">
        <button type="button" ref={cancelStop} disabled={!!jobAction}
          onClick={() => { setConfirmStop(false); stopTrigger.current?.focus(); }}>Batal</button>
        <button type="button" className="stop-button" disabled={!!jobAction} onClick={() => void control('stop')}>Konfirmasi stop</button>
      </div>
    </div>}
    {jobMessage && <p className="notice" role="status">{jobMessage}</p>}
    {jobError && <p className="notice failure" role="alert">{jobError}</p>}
    {error === 'connection' && <Connection stale={!!run} />}
    {error === 'missing' && <p className="notice warning" role="alert">Run tidak ditemukan. Periksa tautan atau kembali ke riwayat.</p>}
    {!run && !error && <p role="status">Memuat detail run…</p>}
    {run && <div className="detail-grid">
        <section className="panel log-panel" aria-labelledby="worker-log">
          <div className="panel-heading">
            <div className="log-label"><Glyph name="terminal" /><h2 id="worker-log">Log worker</h2>
            </div>
            {available && <div className="log-actions">
              {historyMore && <button type="button" onClick={() => setAttempt(attempt + 1)}>Muat bagian berikutnya</button>}
              <button type="button" onClick={() => {
                if (historyMore) {
                  tail.current = true;
                  setAttempt(attempt + 1);
                } else if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
              }} className="primary-button">Ke akhir log</button>
            </div>}
          </div>
          {rotated && <p className="notice" role="status">Berkas log berubah. Pembacaan dimulai dari awal.</p>}
          {available
            ? <pre tabIndex={0} aria-label="Isi log worker" ref={scroll}>{log || 'Menunggu baris log…'}</pre>
            : <p className="empty">{available === false ? 'Log belum tersedia untuk run ini.' : 'Memuat log…'}</p>}
        </section>
        <aside className="detail-aside" aria-label="Ringkasan dan artefak run">
          {activeTraining && <section className="panel detail-card" aria-labelledby="training-progress">
            <h2 id="training-progress">Progres training</h2>
            {progress === undefined ? <p className="detail-muted">Progres epoch belum tersedia.</p> : <>
              <div className="progress-label"><span>Epoch aktual</span><code>{training?.epoch} / {training?.epochs} ({progress}%)</code></div>
              <progress aria-label="Progres epoch training" value={progress} max={100} />
            </>}
          </section>}
          <section className="panel detail-card" aria-labelledby="artifacts">
            <h2 id="artifacts">Artefak tersedia</h2>
            {run.artifacts.length ? <ul className="artifacts">{run.artifacts.map(asset => <li key={asset.id}>
              <div><code>{asset.name}</code><small>{numberFormat.format(asset.size_bytes)} byte</small></div>
              <a className="workspace-button artifact-link" href={asset.href} download aria-label={'Unduh ' + asset.name}>
                <Glyph name="download" />Unduh
              </a>
            </li>)}</ul> : <p className="detail-muted">Belum ada artefak yang tersedia.</p>}
          </section>
          {hasMetrics && !activeTraining && <section className="panel detail-card" aria-labelledby="run-metrics">
            <h2 id="run-metrics">Ringkasan metrik</h2>
            <dl className="run-metrics">
              {training?.map50 !== undefined && <div><dt>mAP@50</dt><dd>{metricFormat.format(training.map50)}</dd></div>}
              {training?.map50_95 !== undefined && <div><dt>mAP@50–95</dt><dd>{metricFormat.format(training.map50_95)}</dd></div>}
            </dl>
          </section>}
          <section className="panel detail-card summary" aria-label="Status run">
            <h2>{training ? 'Parameter & sumber' : 'Ringkasan run'}</h2>
            <dl>
              <div><dt>Status worker</dt><dd>{STATES[run.state] ?? STATES.unknown}</dd></div>
              {run.phase && <div><dt>Fase</dt><dd>{run.phase}</dd></div>}
              {run.exit_code !== null && <div><dt>Kode keluar</dt><dd>{run.exit_code}</dd></div>}
              {training?.dataset && <div><dt>Dataset</dt><dd>{training.dataset}</dd></div>}
              {training?.checkpoint && <div><dt>Checkpoint awal</dt><dd>{training.checkpoint}</dd></div>}
              {training?.batch !== undefined && <div><dt>Batch</dt><dd>{training.batch}</dd></div>}
              {training?.imgsz !== undefined && <div><dt>Ukuran input</dt><dd>{training.imgsz} px</dd></div>}
              {training?.seed !== undefined && <div><dt>Seed</dt><dd>{training.seed}</dd></div>}
            </dl>
            {run.error && <p className="notice failure"><strong>Pesan worker</strong><br />{run.error}</p>}
          </section>
          {run.recipe && <details className="panel run-recipe">
            <summary>Resep training <span>{run.recipe.name ?? ({ ultralytics: 'Ultralytics bawaan', custom: 'Kustom' }[run.recipe.mode] || '—')}</span></summary>
            {run.recipe.auto_tune && <div className="run-recipe-body">
              <h2>Auto-tune</h2>
              {run.recipe.selected && <p>Terpilih · LR {run.recipe.selected.lr0} · {run.recipe.selected.remove_motion_blur ? 'Motion blur dinonaktifkan' : 'Resep awal'}</p>}
              {run.recipe.trials.length > 0 ? <ul>{run.recipe.trials.map(trial => <li key={trial.name}>
                {trial.name === 'without_blur' ? 'Uji tanpa motion blur' : 'Kandidat ' + trial.name?.slice(-1)} · LR {trial.lr0 ?? '—'} · {trial.rejected
                  ? 'Ditolak' : 'mAP50–95 ' + (trial.map50_95?.toFixed(3) ?? '—')}
              </li>)}</ul> : <p>Belum ada hasil kandidat.</p>}
            </div>}
          </details>}
        </aside>
      </div>}
  </>;
}

function WorkerStatus() {
  const [worker, setWorker] = useState<{ mode: string; status: string }>();
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function update() {
      const signal = controller.signal;
      try {
        const response = await fetch(API + '/health', { signal: AbortSignal.any([signal, AbortSignal.timeout(5000)]) });
        const health = await response.json();
        if (!signal.aborted) setWorker(health.worker);
      } catch {
        if (!signal.aborted) setWorker(undefined);
      } finally {
        if (!signal.aborted) timer = setTimeout(() => void update(), 15000);
      }
    }
    void update();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, []);
  const label = worker?.mode === 'fixture' ? 'Mode uji'
    : worker?.status === 'reachable' ? 'Terhubung'
    : worker?.status === 'unavailable' ? 'Tidak terhubung' : 'Belum terverifikasi';
  return <div className="worker-status" data-mode={worker?.status}>
    <span className="worker-dot" aria-hidden="true" />
    <span><strong>Worker Linux</strong><small>{label}</small></span>
  </div>;
}

function App() {
  const detail = /^\/runs\/([^/]+)\/?$/.exec(location.pathname);
  const imports = /^\/imports\/?$/.test(location.pathname);
  const preview = /^\/preview\/?$/.test(location.pathname);
  const jobs = /^\/jobs\/?$/.test(location.pathname);
  return <>
    <a className="skip" href="#main">Ke konten utama</a>
    <header className="site-header"><div className="masthead">
      <a href="/" className="brand">
        <span className="brand-mark"><Glyph name="focus" /></span>
        <span className="brand-name">YOLO Pipeline<small>Konsol On-Prem</small></span>
      </a>
      <nav aria-label="Navigasi utama">
        <a href="/" aria-current={!imports && !preview && !jobs ? detail ? 'location' : 'page' : undefined}><Glyph name="history" />Riwayat run</a>
        <a href="/imports" aria-label="Impor dataset" aria-current={imports ? 'page' : undefined}><Glyph name="dataset" />Dataset</a>
        <a href="/preview" aria-current={preview ? 'page' : undefined}><Glyph name="recipe" />Augmentasi</a>
        <a href="/jobs" aria-current={jobs ? 'page' : undefined}><Glyph name="model" />Training &amp; Detect</a>
      </nav>
      <WorkerStatus />
    </div></header>
    <main className="wrap content" id="main" tabIndex={-1}>
      {jobs ? <Jobs /> : preview ? <Preview /> : imports ? <Imports /> : detail ? <RunView id={detail[1]} /> : <History />}
    </main>
  </>;
}

createRoot(document.getElementById('root')!).render(<App />);
