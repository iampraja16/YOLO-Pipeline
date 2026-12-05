import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { readTrainingRecipe, type TrainingRecipe } from './recipe-handoff';
import './jobs.css';

type Task = 'detect' | 'segment';
type Mode = 'training' | 'detection';
type Stage = 'pretrain' | 'finetune';
type Entry = {
  id: string; name: string; task?: Task | null; project?: string | null; preview_id?: string;
  family?: 'baseline' | 'checkpoint';
};
type Assets = { datasets: Entry[]; checkpoints: Entry[]; sources: Entry[]; enabled?: boolean };
type Recipe = { mode: 'ultralytics' | 'preset' | 'custom'; name?: string; config?: Record<string, unknown> };
type Form = {
  project: string; dataset: string; stage: Stage; task: Task; trainingCheckpoint: string;
  merge: boolean; previous: string; epochs: string; batch: string; imgsz: string;
  background: boolean; tuning: boolean; recipe: Recipe; recipeName: string;
  recipeChanges?: TrainingRecipe['changes'];
  source: string; detectionCheckpoint: string; confidence: string; output: string; seed?: number;
};
type Launch = (
  { kind: 'training'; project: string; stage: Stage; task: Task; dataset_id: string; merge_dataset_id?: string;
    checkpoint_id: string; epochs: number; batch: number; imgsz: number; allow_background: boolean;
    tuning: boolean; augmentation: Recipe; seed?: number }
  | { kind: 'detection'; project: string; source_id: string; checkpoint_id: string; confidence: number; output_name: string }
);
type Operation = { id: string; state: 'preparing' | 'submitted' | 'failed'; run_href?: string; error?: string };
type Pending = { key: string; launch: Launch; operation?: Operation };

const formKey = 'yolo-job-draft-v1';
const pendingKey = 'yolo-job-submit-v1';
const createProjectOption = ':new-project';
const emptyAssets: Assets = { datasets: [], checkpoints: [], sources: [] };
const modelName = (task: Task) => task === 'segment' ? 'Segmentasi' : 'Deteksi';
class RequestError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}
const stageName = (stage: Stage) => stage === 'finetune' ? 'Fine-tune' : 'Pretrain';
const defaultForm: Form = {
  project: '', dataset: '', stage: 'pretrain', task: 'detect', trainingCheckpoint: '',
  merge: false, previous: '', epochs: '100', batch: '16', imgsz: '640',
  background: false, tuning: false, recipe: { mode: 'ultralytics' }, recipeName: '',
  source: '', detectionCheckpoint: '', confidence: '25', output: '',
};
const icons = {
  play: 'm8 5 11 7-11 7z',
  search: 'M21 21l-5-5M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Z',
  arrow: 'M5 12h14m-6-6 6 6-6 6',
  check: 'm5 12 4 4L19 6',
  info: 'M12 11v5m0-8h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z',
};

function Icon({ name }: { name: keyof typeof icons }) {
  return <svg className="job-icon" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={icons[name]} /></svg>;
}

function stored<T>(key: string, fallback: T): T {
  try { return JSON.parse(sessionStorage.getItem(key) ?? 'null') ?? fallback; } catch { return fallback; }
}

function persist(key: string, value: unknown) {
  try { sessionStorage.setItem(key, JSON.stringify(value)); } catch { /* The current page still holds the draft. */ }
}

function initialForm(): Form {
  const form = { ...defaultForm, ...stored(formKey, defaultForm) };
  const query = new URLSearchParams(location.search);
  const handoff = query.get('recipe') === 'preview' ? readTrainingRecipe() : null;
  if (handoff) {
    return {
      ...form, dataset: handoff.dataset || form.dataset, task: handoff.task ?? form.task,
      recipe: handoff.selection, recipeName: handoff.name ?? '', recipeChanges: handoff.changes,
      imgsz: String(handoff.imgsz ?? form.imgsz), seed: handoff.seed,
    };
  }
  return { ...form, dataset: query.get('dataset') ?? form.dataset, project: query.get('project') ?? form.project };
}

async function api<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch('/api/v1' + path, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) {
    const details = result.detail;
    const message = typeof details === 'string'
      ? details
      : Array.isArray(details) ? details.map(item => item.msg).join('. ') : result.message;
    throw new RequestError(message || 'Permintaan gagal. Coba lagi.', response.status);
  }
  return result;
}

function Fields({ children, columns = 2 }: { children: ReactNode; columns?: 2 | 3 }) {
  return <div className="job-fields" data-columns={columns}>{children}</div>;
}

function Select({ label, value, options, placeholder, hint, technical = true, onChange }: {
  label: string; value: string; options: Entry[]; placeholder?: string; hint?: string;
  technical?: boolean; onChange: (value: string) => void;
}) {
  const id = useId();
  return <div className="form-field">
    <label htmlFor={id}>{label}</label>
    <select id={id} className={technical ? 'job-technical' : undefined} value={value}
      aria-describedby={hint ? id + '-hint' : undefined} onChange={event => onChange(event.target.value)}>
      {placeholder !== undefined && <option value="">{placeholder}</option>}
      {options.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select>
    {hint && <p className="field-note" id={id + '-hint'}>{hint}</p>}
  </div>;
}

function Summary({ entries }: { entries: [string, string][] }) {
  return <dl className="job-summary-list">{entries.map(([label, value]) =>
    <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>;
}

export function Jobs() {
  const query = new URLSearchParams(location.search);
  const [mode, setMode] = useState<Mode>(query.get('mode') === 'detect' ? 'detection' : 'training');
  const [checkpointRun, setCheckpointRun] = useState(query.get('checkpoint_run') ?? '');
  const [form, setForm] = useState(initialForm);
  const [projects, setProjects] = useState<Entry[]>([]);
  const [assets, setAssets] = useState<Assets>(emptyAssets);
  const [presets, setPresets] = useState<Entry[]>([]);
  const [assetsReady, setAssetsReady] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [error, setError] = useState('');
  const [assetError, setAssetError] = useState('');
  const [newProject, setNewProject] = useState('');
  const [projectBusy, setProjectBusy] = useState(false);
  const [projectError, setProjectError] = useState('');
  const [review, setReview] = useState<Launch>();
  const [pending, setPending] = useState<Pending | null>(() => stored(pendingKey, null));
  const [sending, setSending] = useState(false);
  const [launchError, setLaunchError] = useState('');
  const dialog = useRef<HTMLDialogElement>(null);
  const projectDialog = useRef<HTMLDialogElement>(null);

  function patch(values: Partial<Form>) { setForm(current => ({ ...current, ...values })); }

  useEffect(() => { persist(formKey, form); }, [form]);
  useEffect(() => { persist(pendingKey, pending); }, [pending]);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setError('');
    api<Entry[]>('/projects', { signal }).then(items => {
      if (signal.aborted) return;
      setProjects(items);
      setForm(current => ({ ...current, project: items.some(item => item.id === current.project) ? current.project : (items[0]?.id ?? '') }));
    }).catch(error => { if (!signal.aborted) setError(error.message); });
    api<{ items: { name: string }[] }>('/presets', { signal }).then(result => {
      if (!signal.aborted) setPresets(result.items.map(item => ({ id: item.name, name: item.name })));
    }).catch(() => { /* The native recipe can still be used. */ });
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    setAssetsReady(false);
    setAssetError('');
    if (!form.project) { setAssets(emptyAssets); return; }
    api<Assets>('/job-assets?' + new URLSearchParams({ project: form.project }), { signal }).then(data => {
      if (signal.aborted) return;
      setAssets(data);
      setAssetsReady(true);
    }).catch(error => {
      if (signal.aborted) return;
      setAssets(emptyAssets);
      setAssetError(error.message);
    });
    return () => controller.abort();
  }, [form.project, refresh]);

  useEffect(() => {
    if (!pending?.operation || pending.operation.state !== 'preparing') return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const active = pending;
    async function poll() {
      try {
        const result = await api<Operation>('/operations/' + encodeURIComponent(active.operation!.id), { signal: controller.signal });
        if (controller.signal.aborted) return;
        setLaunchError('');
        if (result.state === 'preparing') timer = setTimeout(poll, 1100);
        else setPending({ ...active, operation: result });
      } catch {
        if (controller.signal.aborted) return;
        setLaunchError('Status belum dapat dimuat. Menghubungkan ulang…');
        timer = setTimeout(poll, 2000);
      }
    }
    timer = setTimeout(poll, 650);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [pending]);

  const train = mode === 'training';
  const fine = form.stage === 'finetune';
  const checkpoints = assets.checkpoints.filter(item => train
    ? (!item.task || item.task === form.task) && (!fine || item.family !== 'baseline')
    : (!item.task || item.task === 'detect') && item.family !== 'baseline');
  const checkpointForRun = !train && checkpointRun
    ? checkpoints.find(item => item.project && checkpointRun === item.project + '/' + item.name.split(' · ')[0])
    : undefined;
  const selectedCheckpoint = !train && checkpointRun ? checkpointForRun
    : checkpoints.find(item => item.id === (train ? form.trainingCheckpoint : form.detectionCheckpoint))
      ?? checkpoints.find(item => (fine || !train) ? item.project === form.project : item.family === 'baseline')
      ?? checkpoints[0];
  const dataset = assets.datasets.find(item => item.id === form.dataset || item.preview_id === form.dataset);
  const datasetOptions = assets.datasets.filter(item => !item.task || item.task === form.task);
  const oldDataset = datasetOptions.find(item => item.id === form.previous);
  const source = assets.sources.find(item => item.id === form.source);
  const recipeName = form.recipe.mode === 'custom' ? (form.recipeName || 'Draf studio')
    : form.recipe.mode === 'preset' ? (form.recipe.name || 'Preset')
    : 'Ultralytics bawaan';
  const requested = pending?.operation;
  const locked = sending || requested?.state === 'preparing' || Boolean(pending && !requested);
  const compatible = !dataset?.task || dataset.task === form.task;
  const target = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(form.output);
  const missing = [
    !form.project && 'Pilih proyek.',
    form.project && !assetsReady && !assetError && 'Sumber proyek sedang dimuat.',
    assetsReady && !selectedCheckpoint && 'Pilih checkpoint yang sesuai.',
    assetsReady && train && form.batch !== '' && Number(form.batch) === 0 && 'Batch harus -1 (otomatis) atau lebih besar dari 0.',
    assetsReady && train && (!dataset || !compatible) && 'Pilih dataset yang sesuai dengan task.',
    assetsReady && train && fine && form.merge && (!oldDataset || oldDataset.id === dataset?.id) && 'Pilih dataset sebelumnya yang berbeda.',
    assetsReady && !train && !source && 'Pilih folder gambar.',
    assetsReady && !train && !target && 'Nama hasil harus diawali huruf atau angka. Gunakan hingga 64 huruf, angka, tanda hubung, atau garis bawah.',
  ].filter((message): message is string => typeof message === 'string');
  const ready = assetsReady && assets.enabled !== false && missing.length === 0;
  const showMissing = missing.length > 0 && !assetError && assets.enabled !== false;
  const parameterText = (form.epochs || '—') + ' ep · '
    + (form.batch === '-1' ? 'batch otomatis' : 'b' + (form.batch || '—')) + ' · ' + (form.imgsz || '—') + ' px';
  const recipeChanges = form.recipeChanges ?? [];
  const hasStudioDraft = form.recipe.mode === 'custom' || recipeChanges.length > 0;
  const changeText = recipeChanges.map(({ label, before, after }) => label + ' ' + before + ' → ' + after).join(' · ');
  const studioDetails = [changeText, form.seed !== undefined ? 'Seed ' + form.seed : ''].filter(Boolean).join(' · ');
  const rows: [string, string][] = train ? [
    ['Proyek', form.project || '—'],
    ['Stage & task', stageName(form.stage) + ' · ' + modelName(form.task)],
    ['Dataset', dataset?.name ?? '—'],
    ...(fine && form.merge ? [['Dataset sebelumnya', oldDataset?.name ?? '—'] as [string, string]] : []),
    ['Checkpoint', selectedCheckpoint?.name ?? '—'],
    ['Parameter', parameterText],
    ['Background', form.background ? 'Diizinkan' : 'Tidak diizinkan'],
    ['Augmentasi', recipeName],
    ...(recipeChanges.length ? [['Selisih resep', String(recipeChanges.length) + ' perubahan'] as [string, string]] : []),
    ...(fine && form.task === 'detect' ? [['Auto-tune', form.tuning ? 'Aktif' : 'Nonaktif'] as [string, string]] : []),
  ] : [
    ['Proyek', form.project || '—'],
    ['Sumber citra', source?.name ?? '—'],
    ['Checkpoint', selectedCheckpoint?.name ?? '—'],
    ['Ambang keyakinan', (form.confidence || '—') + '%'],
    ['Nama tujuan', form.output || '—'],
    ['Artefak keluaran', 'cvat.zip'],
  ];
  const previewHref = '/preview?' + new URLSearchParams({
    ...(dataset?.preview_id ? { dataset: dataset.preview_id } : {}), task: form.task, from: 'jobs',
  });

  function changeMode(next: Mode) {
    setMode(next);
    const nextQuery = new URLSearchParams(location.search);
    nextQuery.delete('recipe');
    if (next === 'detection') nextQuery.set('mode', 'detect');
    else nextQuery.delete('mode');
    history.replaceState(null, '', '/jobs' + (nextQuery.size ? '?' + nextQuery : ''));
  }

  function clearCheckpointRun(project = form.project) {
    if (!checkpointRun) return;
    setCheckpointRun('');
    const nextQuery = new URLSearchParams(location.search);
    nextQuery.delete('checkpoint_run');
    if (project) nextQuery.set('project', project);
    history.replaceState(null, '', '/jobs' + (nextQuery.size ? '?' + nextQuery : ''));
  }

  function selectProject(project: string) {
    if (project === createProjectOption) {
      setProjectError('');
      projectDialog.current?.showModal();
      return;
    }
    clearCheckpointRun(project);
    patch({ project, trainingCheckpoint: '', detectionCheckpoint: '' });
  }

  async function createProject(event: FormEvent) {
    event.preventDefault();
    setProjectBusy(true);
    setProjectError('');
    try {
      const project = await api<Entry>('/projects', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: newProject.trim() }),
      });
      setProjects(current => [...current.filter(item => item.id !== project.id), project]);
      selectProject(project.id);
      setNewProject('');
      projectDialog.current?.close();
    } catch (error) {
      setProjectError(error instanceof Error ? error.message : 'Proyek gagal dibuat.');
    } finally {
      setProjectBusy(false);
    }
  }

  function openReview(event: FormEvent) {
    event.preventDefault();
    if (!ready || !selectedCheckpoint) return;
    const base = { project: form.project, checkpoint_id: selectedCheckpoint.id };
    if (train && dataset) {
      setReview({
        ...base, kind: 'training', stage: form.stage, task: form.task, dataset_id: dataset.id,
        merge_dataset_id: fine && form.merge ? oldDataset?.id : undefined, epochs: Number(form.epochs), batch: Number(form.batch),
        imgsz: Number(form.imgsz), allow_background: form.background, tuning: fine && form.task === 'detect' && form.tuning,
        augmentation: form.recipe, seed: form.seed,
      });
    } else if (!train && source) {
      setReview({ ...base, kind: 'detection', source_id: source.id, confidence: Number(form.confidence) / 100, output_name: form.output });
    }
    dialog.current?.showModal();
  }

  async function submit(item: Pending) {
    setPending(item);
    persist(pendingKey, item);
    setSending(true);
    setLaunchError('');
    dialog.current?.close();
    try {
      const operation = await api<Operation>('/runs', {
        method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': item.key },
        body: JSON.stringify(item.launch), signal: AbortSignal.timeout(15000),
      });
      setPending({ ...item, operation });
    } catch (error) {
      setLaunchError(error instanceof Error ? error.message : 'Job belum dapat dikonfirmasi.');
      if (error instanceof RequestError && error.status >= 400 && error.status < 500) {
        setPending(null);
        persist(pendingKey, null);
      }
    } finally {
      setSending(false);
    }
  }

  const href = requested?.run_href;
  const runHref = href && /^\/runs\/[A-Za-z0-9_-]+\/?$/.test(href) ? href : '';
  const modeIcon = train ? 'play' : 'search';
  const projectField = <Select label="Proyek" value={form.project}
    options={[...projects, { id: createProjectOption, name: '+ Buat proyek baru…' }]}
    placeholder={projects.length ? 'Pilih proyek' : 'Belum ada proyek'} onChange={selectProject} />;
  const assetStatus = !assetsReady && form.project && !assetError
    ? <p className="field-note" role="status">Memuat sumber proyek…</p>
    : null;
  const checkpointField = <Select label={train && fine ? 'Checkpoint awal (fine-tune)' : 'Checkpoint'}
    value={selectedCheckpoint?.id ?? ''} options={checkpoints} placeholder="Pilih checkpoint"
    hint={!train ? (checkpointRun && assetsReady && !checkpointForRun
      ? 'Checkpoint dari run ini tidak tersedia. Pilih checkpoint lain.'
      : 'Nama run membantu membedakan checkpoint proyek.') : undefined}
    onChange={id => {
      if (train) patch({ trainingCheckpoint: id });
      else {
        clearCheckpointRun();
        patch({ detectionCheckpoint: id });
      }
    }} />;

  return <div className="job-workspace">
    <header className="page-heading job-heading">
      <div>
        <h1>Jalankan job</h1>
        <p>{train
          ? 'Siapkan parameter job dan tinjau ringkasan sebelum mengirim ke worker Linux.'
          : 'Jalankan inferensi checkpoint pada folder citra terdaftar untuk menghasilkan paket pra-anotasi CVAT.'}</p>
      </div>
      <div className="job-switch" role="group" aria-label="Mode job">
        <button type="button" aria-pressed={train} onClick={() => changeMode('training')}>Training</button>
        <button type="button" aria-pressed={!train} onClick={() => changeMode('detection')}>Detect</button>
      </div>
    </header>
    {(error || assetError) && <div className="notice failure" role="alert">
      {error || assetError} <button type="button" onClick={() => setRefresh(value => value + 1)}>Coba lagi</button>
    </div>}
    {assets.enabled === false && <p className="notice warning">Hubungkan ke backend Linux untuk menjalankan job.</p>}
    {!pending && launchError && <p className="notice failure" role="alert">{launchError}</p>}
    {pending && <section className="job-feedback panel" aria-label="Status peluncuran" data-state={sending ? 'preparing' : requested?.state}>
      <div className="job-feedback-content">
        <span className="job-section-icon"><Icon name={requested?.state === 'submitted' ? 'check' : 'info'} /></span>
        <div>
          <p role="status"><strong>{pending.launch.kind === 'training' ? 'Training' : 'Detect'} · {pending.launch.project}</strong><br />{sending ? 'Mengirim job…' : requested ? {
            submitted: 'Job diterima. Pantau progres di run.',
            preparing: 'Menyiapkan job…',
            failed: requested.error || 'Job gagal disiapkan.',
          }[requested.state] : 'Pengiriman job belum terkonfirmasi.'}</p>
          {launchError && <p className="job-feedback-error" role="alert">{launchError}</p>}
        </div>
      </div>
      <div className="job-inline">
        {runHref && <a className="job-cta" href={runHref}>Buka run <Icon name="arrow" /></a>}
        {!sending && !requested && <button type="button" onClick={() => void submit(pending)}>Cek pengiriman</button>}
        {!sending && requested && requested.state !== 'preparing' && <button type="button" onClick={() => setPending(null)}>Tutup</button>}
      </div>
    </section>}
    <div className="job-layout">
      <form className="job-form" id="job-configuration" onSubmit={openReview}>
        {train ? <>
          <section className="job-section panel" aria-labelledby="job-config-heading">
            <h2 id="job-config-heading">Proyek dan sumber</h2>
            <Fields>
              {projectField}
              <Select label="Jenis training" technical={false} value={form.stage}
                options={[{ id: 'pretrain', name: 'Pretrain' }, { id: 'finetune', name: 'Fine-tune' }]}
                onChange={stage => patch({ stage: stage as Stage, trainingCheckpoint: '' })} />
              <Select label="Task" technical={false} value={form.task}
                options={[{ id: 'detect', name: 'Deteksi (bounding box)' }, { id: 'segment', name: 'Segmentasi (polygon)' }]}
                onChange={task => patch({ task: task as Task, trainingCheckpoint: '' })} />
              {checkpointField}
            </Fields>
            <Select label="Dataset training" value={dataset?.id ?? ''} options={datasetOptions} placeholder="Pilih dataset"
              onChange={id => patch({ dataset: id })} />
            {assetStatus}
            {assetsReady && !datasetOptions.length && <p className="field-note">Dataset belum tersedia untuk task ini. <a href="/imports">Impor dataset</a>.</p>}
            {fine && <>
              <label className="check-control"><input type="checkbox" checked={form.merge} onChange={event => patch({ merge: event.target.checked })} />
                Gabungkan data lama dan data baru sebelum training</label>
              {form.merge && <Select label="Dataset sebelumnya" value={form.previous}
                options={datasetOptions.filter(item => item.id !== dataset?.id)} placeholder="Pilih dataset sebelumnya"
                onChange={id => patch({ previous: id })} />}
            </>}
          </section>
          <section className="job-section panel" aria-labelledby="job-recipe-heading">
            <h2 id="job-recipe-heading">Parameter &amp; augmentasi</h2>
            <Fields columns={3}>
              <label className="form-field">Epoch<input type="number" min="1" step="1" required value={form.epochs}
                onChange={event => patch({ epochs: event.target.value })} /></label>
              <label className="form-field">Batch<input type="number" min="-1" step="1" required value={form.batch}
                onChange={event => patch({ batch: event.target.value })} /></label>
              <label className="form-field">Ukuran input (px)<input type="number" min="32" max="1280" step="32" required value={form.imgsz}
                onChange={event => patch({ imgsz: event.target.value })} /></label>
            </Fields>
            <div className="job-recipe">
              <div className="job-recipe-selection">
                <Select label="Resep" technical={false} value={form.recipe.mode === 'custom' ? ':studio' : (form.recipe.name || ':native')} options={[
                  { id: ':native', name: 'Ultralytics bawaan' },
                  ...(form.recipe.mode === 'custom' ? [{ id: ':studio', name: recipeName }] : []),
                  ...presets,
                ]} onChange={id => {
                  if (id === ':native') patch({ recipe: { mode: 'ultralytics' }, recipeName: '', recipeChanges: undefined });
                  else if (id !== ':studio') patch({ recipe: { mode: 'preset', name: id }, recipeName: '', recipeChanges: undefined });
                }} />
                {hasStudioDraft && <span className="job-draft-badge">Draf dari Studio</span>}
                {studioDetails && <p className="job-recipe-details">{studioDetails}</p>}
              </div>
              <a className="job-studio-link" href={previewHref}>Ubah di Studio</a>
            </div>
            <div className="job-checks">
              <label className="check-control"><input type="checkbox" checked={form.background}
                onChange={event => patch({ background: event.target.checked })} /> Izinkan citra background tanpa anotasi</label>
              {fine && form.task === 'detect' && <label className="check-control"><input type="checkbox" checked={form.tuning}
                onChange={event => patch({ tuning: event.target.checked })} /> Aktifkan auto-tune</label>}
            </div>
          </section>
        </> : <section className="job-section job-detect panel" aria-labelledby="job-detect-heading">
          <h2 id="job-detect-heading">Konfigurasi Detect</h2>
          {projectField}
          {checkpointField}
          <Select label="Folder gambar" value={form.source} options={assets.sources} placeholder="Pilih folder server"
            onChange={id => patch({ source: id })} />
          {assetStatus}
          <Fields>
            <div className="form-field">
              <label htmlFor="job-confidence">Ambang keyakinan (%)</label>
              <input id="job-confidence" type="number" min="0" max="100" step="0.1" required aria-describedby="job-confidence-hint"
                value={form.confidence} onChange={event => patch({ confidence: event.target.value })} />
              <p className="field-note" id="job-confidence-hint">Nilai awal 25% untuk menangkap objek kecil sebelum kurasi di CVAT.</p>
            </div>
            <div className="form-field">
              <label htmlFor="job-output">Nama hasil</label>
              <input id="job-output" required maxLength={64} pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,63}"
                value={form.output} placeholder="contoh-hasil" aria-describedby="job-output-hint"
                onChange={event => patch({ output: event.target.value })} />
              <p className="field-note" id="job-output-hint">Gunakan nama unik untuk folder paket <code>cvat.zip</code>.</p>
            </div>
          </Fields>
        </section>}
      </form>
      <aside className="panel job-summary" aria-labelledby="job-summary-heading">
        <h2 className="job-summary-heading" id="job-summary-heading">Ringkasan {train ? 'job' : 'Detect'}</h2>
        <Summary entries={rows} />
        <div className="job-summary-actions">
          {showMissing && <div className="job-missing" id="job-blockers">
            <Icon name="info" />
            <ul>{missing.map(message => <li key={message}>{message}</li>)}</ul>
          </div>}
          <button type="submit" form="job-configuration" className="primary-button job-primary" disabled={!ready || locked}
            aria-describedby={showMissing ? 'job-blockers' : undefined}>
            <Icon name={modeIcon} /> Tinjau konfigurasi
          </button>
          <p className="field-note">{train ? 'Job tetap berjalan di worker meski tab ditutup.'
            : 'Setelah konfirmasi, buka detail run untuk memantau job dan mengunduh paket CVAT.'}</p>
        </div>
      </aside>
    </div>
    <dialog className="job-dialog" ref={dialog} aria-labelledby="job-review-title" aria-describedby="job-review-description">
      <header className="job-summary-heading">
        <h2 id="job-review-title">Konfirmasi {train ? 'training' : 'Detect'}</h2>
        <p className="field-note" id="job-review-description">Periksa konfigurasi sebelum mengirim job ke server.</p>
      </header>
      <Summary entries={rows} />
      <footer className="job-dialog-actions job-inline">
        <button type="button" autoFocus onClick={() => dialog.current?.close()}>Kembali</button>
        <button className="primary-button" type="button" disabled={locked || !review}
          onClick={() => review && void submit({ key: crypto.randomUUID(), launch: review })}>
          {train ? 'Mulai training' : 'Mulai Detect'}
        </button>
      </footer>
    </dialog>
    <dialog className="job-dialog" ref={projectDialog} aria-labelledby="job-new-project-title"
      onCancel={event => { if (projectBusy) event.preventDefault(); }}>
      <header className="job-summary-heading"><h2 id="job-new-project-title">Buat proyek baru</h2></header>
      <form onSubmit={createProject} className="job-new-project-form">
        <label className="form-field">Nama proyek<input autoFocus required pattern="[A-Za-z0-9][A-Za-z0-9_\-]{0,63}"
          value={newProject} onChange={event => setNewProject(event.target.value)} /></label>
        {projectError && <p role="alert" className="job-feedback-error">{projectError}</p>}
        <div className="job-inline job-dialog-actions">
          <button type="button" disabled={projectBusy} onClick={() => projectDialog.current?.close()}>Kembali</button>
          <button className="primary-button" type="submit" disabled={projectBusy}>Buat proyek</button>
        </div>
      </form>
    </dialog>
  </div>;
}
