import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import { cancelZip, sendZip } from './upload';
import './imports.css';

type Entry = { id: string; name: string };
type Sample = {
  split: string; image: string; source_image: string; width: number; height: number; href: string;
  annotations: Array<{ class_id: number; coordinates: number[] }>;
};
type Report = {
  format: string; task: string; seed: number | null; classes: string[];
  source_kind?: 'zip' | 'server'; source_name?: string;
  class_mapping: Array<{ source_id: number; class_id: number; name: string }>;
  splits: Record<string, { images: number; objects: number; background: number; missing_labels: number; classes: Record<string, number> }>;
  samples: Sample[];
};
type Job = {
  id: string; state: 'inspecting' | 'ready' | 'failed' | 'published';
  error?: string | null; report?: Report | null; dataset?: Entry | null;
};

const FORMATS: Record<string, string> = {
  auto: 'Deteksi otomatis', cvat_yolo: 'CVAT YOLO 1.1', ultralytics_yolo: 'Ultralytics YOLO / Roboflow', coco: 'COCO Instances',
};
const STATUS: Record<Job['state'], string> = {
  inspecting: 'Memeriksa', ready: 'Pemeriksaan lulus', failed: 'Gagal', published: 'Terbit',
};
const formatNumber = new Intl.NumberFormat('id-ID');
const formatPercent = new Intl.NumberFormat('id-ID', { style: 'percent' });
const formatDisk = new Intl.NumberFormat('id-ID', { style: 'unit', unit: 'gigabyte', maximumFractionDigits: 1 });

async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const deadline = AbortSignal.timeout(12000);
  const response = await fetch('/api/v1' + path, {
    ...options,
    signal: options.signal ? AbortSignal.any([options.signal, deadline]) : deadline,
    headers: options.body ? { 'Content-Type': 'application/json' } : undefined,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Permintaan gagal. Periksa isian atau akses, lalu coba lagi.');
  }
  return response.json();
}

function errorText(error: unknown): string {
  if (error instanceof TypeError || error instanceof DOMException) return 'Koneksi ke server gagal. Coba lagi.';
  return error instanceof Error ? error.message : 'Permintaan gagal. Coba lagi.';
}

function previewUrl(path: string) {
  return /^\/api\/v1\//.test(path) ? path : undefined;
}

function SamplePreview({ report }: { report: Report }) {
  const [index, setIndex] = useState(0);
  const [overlay, setOverlay] = useState(true);
  const [broken, setBroken] = useState(false);
  const sample = report.samples[index];
  if (!sample) return <p className="empty">Sampel gambar belum tersedia.</p>;
  const labels = new Map<number, number>();
  for (const item of sample.annotations) labels.set(item.class_id, (labels.get(item.class_id) ?? 0) + 1);

  return <section className="sample-preview" aria-labelledby="import-sample-title">
    <h3 id="import-sample-title">Pratinjau sampel pemeriksaan</h3>
    <div className="sample-controls">
      <label className="form-field" htmlFor="sample-image">Sampel gambar
      <select id="sample-image" value={index} onChange={event => {
        setIndex(Number(event.target.value));
        setBroken(false);
      }}>
        {report.samples.map((item, position) =>
          <option key={item.image} value={position}>{item.split} · {item.source_image}</option>)}
      </select></label>
      <label className="check-control"><input type="checkbox" checked={overlay} onChange={event => setOverlay(event.target.checked)} /> Tampilkan anotasi</label>
    </div>
    {broken ? <p className="notice warning" role="alert">Sampel gambar gagal dimuat.</p> :
      <figure>
        <div className="sample-canvas">
          <div style={{ '--sample-ratio': sample.width / sample.height } as CSSProperties}>
            <img src={previewUrl(sample.href)} width={sample.width} height={sample.height}
              alt={'Sampel ' + sample.split + ' dengan ' + sample.annotations.length + ' objek'} onError={() => setBroken(true)} />
            {overlay && <svg aria-hidden="true" viewBox={`0 0 ${sample.width} ${sample.height}`} preserveAspectRatio="none">
              {sample.annotations.map(({ class_id, coordinates }, annotationIndex) => {
                const [x, y, w, h] = coordinates;
                const color = class_id === 0 ? 'var(--annotation-plate, #22c55e)' : class_id === 1
                  ? 'var(--annotation-secondary, #f59e0b)' : `hsl(${(78 + class_id * 137.5) % 360} 95% 66%)`;
                if (report.task === 'detect') return <rect key={annotationIndex}
                  x={(x - w / 2) * sample.width} y={(y - h / 2) * sample.height}
                  width={w * sample.width} height={h * sample.height} stroke={color} />;
                return <polygon key={annotationIndex} stroke={color}
                  points={coordinates.map((value, coordinate) => value * (coordinate % 2 ? sample.height : sample.width)).join(' ')} />;
              })}
            </svg>}
          </div>
        </div>
        <figcaption>
          <code>{sample.source_image}</code>
          <p>Split {sample.split} · {formatNumber.format(sample.width)} × {formatNumber.format(sample.height)} piksel</p>
          <p>{labels.size ? Array.from(labels, ([id, count]) => (report.classes[id] ?? id) + ' × ' + count).join(' · ') : 'Gambar background'}</p>
        </figcaption>
      </figure>}
  </section>;
}

function Inspection({ report }: { report: Report }) {
  const splits = Object.entries(report.splits);
  const missingLabels = splits.reduce((total, [, counts]) => total + counts.missing_labels, 0);
  return <>
    <div className="inspection-body">
      <div className="inspection-cards">
        <dl className="inspection-splits" aria-label="Ringkasan split">
          {splits.map(([split, counts]) => <div className="inspection-stat" key={split}>
            <dt>Split {split}</dt>
            <dd>{formatNumber.format(counts.images)} gambar</dd>
            <dd className="inspection-stat-note">{formatNumber.format(counts.objects)} objek · {formatNumber.format(counts.background)} background</dd>
          </div>)}
        </dl>
        <div className="inspection-stat inspection-class-stat">
          <p>Pemetaan kelas</p>
          <strong>{report.class_mapping.length === 1
            ? <code>{report.class_mapping[0].class_id} → {report.class_mapping[0].name}</code>
            : formatNumber.format(report.classes.length) + ' kelas'}</strong>
          <p className="inspection-stat-note">{report.seed == null ? 'Split sumber dipertahankan' : 'Seed ' + report.seed}</p>
        </div>
      </div>
      {missingLabels > 0 && <p>{formatNumber.format(missingLabels)} gambar tanpa berkas label disertakan sebagai background sesuai pilihan Anda.</p>}
      <details>
        <summary>Pemetaan kelas ({report.classes.length})</summary>
        <div className="table-scroll" role="region" aria-label="Pemetaan kelas" tabIndex={0}>
          <table>
            <thead><tr><th scope="col">Kelas</th><th scope="col">ID sumber</th><th scope="col">ID YOLO</th>
              {Object.keys(report.splits).map(split => <th key={split} scope="col">Objek {split}</th>)}</tr></thead>
            <tbody>{report.class_mapping.map(mapping => <tr key={mapping.class_id}>
              <th scope="row">{mapping.name}</th><td>{mapping.source_id}</td><td>{mapping.class_id}</td>
              {Object.entries(report.splits).map(([split, counts]) =>
                <td key={split}>{formatNumber.format(counts.classes[mapping.name] ?? counts.classes[mapping.class_id] ?? 0)}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
      </details>
    </div>
    <SamplePreview report={report} />
  </>;
}

function JobStatus({ state }: { state: Job['state'] }) {
  const appearance = { inspecting: 'running', failed: 'failed', ready: 'ready', published: 'completed' };
  return <span className="status" data-state={appearance[state]}><span aria-hidden="true" />{STATUS[state]}</span>;
}

export function Imports() {
  const initial = new URLSearchParams(location.search).get('id') ?? '';
  const [selected, setSelected] = useState(initial);
  const [job, setJob] = useState<Job>();
  const [jobs, setJobs] = useState<Job[]>();
  const [sources, setSources] = useState<Entry[]>();
  const [sourcesError, setSourcesError] = useState('');
  const [jobsError, setJobsError] = useState('');
  const [detailError, setDetailError] = useState('');
  const [availableDisk, setAvailableDisk] = useState<number>();
  const [refresh, setRefresh] = useState(0);
  const [method, setMethod] = useState<'server' | 'zip'>('server');
  const [source, setSource] = useState('');
  const [file, setFile] = useState<File>();
  const [format, setFormat] = useState('auto');
  const [task, setTask] = useState('detect');
  const [background, setBackground] = useState(false);
  const [bytes, setBytes] = useState<number>();
  const [paused, setPaused] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [cancelled, setCancelled] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState('');
  const [name, setName] = useState('');
  const [publishing, setPublishing] = useState(false);
  const [publishError, setPublishError] = useState('');
  const transfer = useRef<AbortController | undefined>(undefined);
  const zipPicker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    api<{ items: Entry[] }>('/imports/sources', { signal }).then(({ items }) => {
      setSources(items);
      setSourcesError('');
    }).catch(error => { if (!signal.aborted) setSourcesError(errorText(error)); });
    api<{ items: Job[] }>('/imports', { signal }).then(({ items }) => {
      setJobs(items);
      setJobsError('');
    }).catch(error => { if (!signal.aborted) setJobsError(errorText(error)); });
    fetch('/api/v1/health', { signal: AbortSignal.any([signal, AbortSignal.timeout(8000)]) }).then(async response => {
      if (!response.ok && response.status !== 503) throw new Error();
      const data = await response.json();
      const free = data.storage?.datasets?.free_bytes;
      if (!signal.aborted) setAvailableDisk(typeof free === 'number' && Number.isFinite(free) && free >= 0 ? free : undefined);
    }).catch(() => { if (!signal.aborted) setAvailableDisk(undefined); });
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    if (!selected) return;
    const controller = new AbortController();
    const { signal } = controller;
    let timer: ReturnType<typeof setTimeout>;
    async function update() {
      try {
        const next = await api<Job>('/imports/' + encodeURIComponent(selected), { signal });
        if (signal.aborted) return;
        setJob(next);
        setDetailError('');
        setJobs(items => items?.map(item => item.id === next.id ? next : item));
        if (next.state === 'inspecting') timer = setTimeout(update, 1000);
      } catch (error) {
        if (!signal.aborted) setDetailError(errorText(error));
      }
    }
    void update();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [selected, refresh]);

  useEffect(() => () => transfer.current?.abort(), []);

  function select(id: string, result?: Job) {
    setSelected(id);
    setJob(result);
    setDetailError('');
    setPublishError('');
    setName('');
    history.replaceState(null, '', '/imports?' + new URLSearchParams({ id }));
  }

  async function inspect(event: FormEvent) {
    event.preventDefault();
    if (transfer.current) return;
    setStartError('');
    setStarting(true);
    setPaused(false);
    setCancelled(false);
    const controller = new AbortController();
    transfer.current = controller;
    try {
      const input = method === 'zip' && file
        ? { upload_id: await sendZip(file, controller.signal, setBytes) }
        : { source_id: source };
      const result = await api<Job>('/imports', {
        method: 'POST', signal: controller.signal,
        body: JSON.stringify({ ...input, format, task, allow_background: background }),
      });
      setJobs(items => [result, ...(items ?? []).filter(item => item.id !== result.id)]);
      select(result.id, result);
      setRefresh(value => value + 1);
    } catch (error) {
      if (controller.signal.aborted) setPaused(true);
      else setStartError(error instanceof TypeError && method === 'zip'
        ? 'Koneksi unggahan terputus. Lanjutkan untuk mengirim bagian yang tersisa.'
        : errorText(error));
    } finally {
      transfer.current = undefined;
      setStarting(false);
    }
  }

  async function cancelUpload() {
    if (!file || transfer.current) return;
    setCancelling(true);
    setPaused(false);
    setStartError('');
    const controller = new AbortController();
    transfer.current = controller;
    try {
      await cancelZip(file, AbortSignal.any([controller.signal, AbortSignal.timeout(12000)]));
      setFile(undefined);
      setBytes(undefined);
      setCancelled(true);
      if (zipPicker.current) zipPicker.current.value = '';
    } catch (error) {
      setStartError(errorText(error));
    } finally {
      transfer.current = undefined;
      setCancelling(false);
    }
  }

  async function publish(event: FormEvent) {
    event.preventDefault();
    if (transfer.current || publishing || !job || job.state !== 'ready') return;
    setPublishing(true);
    setPublishError('');
    try {
      const result = await api<Job>('/imports/' + encodeURIComponent(job.id) + '/publish', {
        method: 'POST', body: JSON.stringify({ name: name.trim() }),
      });
      setJob(result);
      setJobs(items => items?.map(item => item.id === result.id ? result : item));
    } catch (error) {
      setPublishError(errorText(error));
    } finally {
      setPublishing(false);
    }
  }

  const hasTransfer = method === 'zip' && file;
  const retryUpload = hasTransfer && (paused || startError) && bytes !== file.size;
  const uploadFraction = hasTransfer && bytes !== undefined ? bytes / file.size : undefined;
  const displayProgress = uploadFraction !== undefined ? formatPercent.format(Math.floor(uploadFraction * 100) / 100) : '';
  const detectedFormat = format === 'auto' && job?.report && job.report.format !== 'auto'
    ? FORMATS[job.report.format] ?? job.report.format : undefined;

  return <div className="import-workspace">
    <header className="page-heading">
      <div><h1>Dataset dan impor</h1><p>Impor arsip ZIP atau folder server, periksa anotasi dan split, lalu terbitkan dataset siap training.</p></div>
      <div className="import-heading-actions">
        {availableDisk !== undefined && <span className="import-storage">Ruang disk tersedia: {formatDisk.format(availableDisk / 1e9)}</span>}
        <button type="button" disabled={publishing} aria-label="Muat ulang" title="Muat ulang" onClick={() => setRefresh(value => value + 1)}>
          <svg className="workspace-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
            strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M20 8a8 8 0 1 0 0 8M20 3v5h-5" /></svg>
        </button>
      </div>
    </header>
    <div className="import-grid">
      <section className="panel import-source" aria-labelledby="source-heading">
        <div className="panel-heading">
          <h2 id="source-heading">Sumber &amp; konfigurasi</h2>
          <p>Pilih sumber data dan aturan validasi sebelum pemeriksaan.</p>
        </div>
        <form className="import-form" onSubmit={inspect}>
          <fieldset disabled={starting || cancelling || publishing}>
            <legend className="import-legend">Sumber dataset</legend>
            <div className="source-choices">
              <label><input type="radio" name="source-method" checked={method === 'server'} onChange={() => {
                setMethod('server'); setFile(undefined); setBytes(undefined); setPaused(false); setCancelled(false); setStartError('');
              }} /><span>Folder server</span></label>
              <label><input type="radio" name="source-method" checked={method === 'zip'} onChange={() => { setMethod('zip'); setStartError(''); }} /><span>Unggah ZIP</span></label>
            </div>
            {method === 'server' ? <div className="form-field">
              <label htmlFor="import-source">Folder sumber</label>
              <select id="import-source" value={source} required onChange={event => setSource(event.target.value)}>
                <option value="">{sources ? 'Pilih folder yang terdaftar' : 'Memuat folder…'}</option>
                {sources?.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
              {sourcesError && <p className="notice failure" role="alert">{sourcesError}</p>}
              {sources?.length === 0 && <p className="field-note">Belum ada folder sumber. Gunakan Unggah ZIP atau minta pengelola server mendaftarkan folder.</p>}
            </div> : <div className="form-field">
              <label htmlFor="import-zip">Berkas ZIP</label>
              <input id="import-zip" ref={zipPicker} type="file" accept=".zip,application/zip" required onChange={event => {
                setFile(event.target.files?.[0]); setBytes(undefined); setPaused(false); setCancelled(false); setStartError('');
              }} />
              <p className="field-note">Jika unggahan terputus, pilih ZIP yang sama untuk melanjutkan.</p>
            </div>}
            {hasTransfer && bytes !== undefined && uploadFraction !== undefined && <div className="upload-progress">
              <div className="upload-label"><code>{file.name}</code><span>{displayProgress}</span></div>
              <div className="upload-track" role="progressbar" aria-label="Progres unggahan ZIP"
                aria-valuenow={bytes} aria-valuemax={file.size} aria-valuetext={displayProgress}>
                <div style={{ transform: `scaleX(${uploadFraction})` }} />
              </div>
              <p className="field-note">{formatNumber.format(bytes)} / {formatNumber.format(file.size)} byte diterima
                {bytes === file.size && <strong>Transfer selesai</strong>}</p>
            </div>}
            <div className="import-options">
              <div className="form-field"><label htmlFor="import-format">Format anotasi</label>
                <select id="import-format" value={format} onChange={event => setFormat(event.target.value)}>
                  {Object.entries(FORMATS).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
                </select>
                {detectedFormat && <p className="field-note">Hasil terakhir terdeteksi sebagai {detectedFormat}.</p>}
              </div>
              <div className="form-field"><label htmlFor="import-task">Task</label>
                <select id="import-task" value={task} onChange={event => setTask(event.target.value)}>
                  <option value="detect">Deteksi (bounding box)</option><option value="segment">Segmentasi (polygon)</option>
                </select>
              </div>
            </div>
            <label className="check-control import-background">
              <input type="checkbox" checked={background} onChange={event => setBackground(event.target.checked)}
                aria-labelledby="import-background-label" aria-describedby="import-background-note" />
              <span><span id="import-background-label">Izinkan gambar background</span>
                <span id="import-background-note" className="field-note">Sertakan gambar tanpa objek sebagai sampel negatif.</span></span>
            </label>
          </fieldset>
          {starting && <p className="field-note" role="status">
            {hasTransfer && bytes === undefined ? 'Memeriksa identitas ZIP…' : 'Mengirim dan menyiapkan pemeriksaan…'}
          </p>}
          {cancelling && <p className="field-note" role="status">Membatalkan unggahan…</p>}
          {paused && <p className="notice warning" role="status">Unggahan dijeda. Lanjutkan untuk memeriksa byte yang sudah diterima.</p>}
          {cancelled && method === 'zip' && <p className="notice" role="status">Unggahan dibatalkan.</p>}
          {startError && <p className="notice failure" role="alert">{startError}</p>}
          <div className="import-actions">
            <button className="primary-button" type="submit" disabled={starting || cancelling || publishing || (method === 'server' ? !source : !file)}>
              {retryUpload ? 'Lanjutkan unggahan' : hasTransfer && bytes !== file.size ? 'Unggah dan periksa' : 'Periksa dataset'}
            </button>
            {starting && hasTransfer && bytes !== file.size &&
              <button type="button" onClick={() => transfer.current?.abort()}>Jeda unggahan</button>}
            {!starting && !cancelling && retryUpload && <button type="button" onClick={() => void cancelUpload()}>Batalkan unggahan</button>}
          </div>
        </form>
      </section>
      <section className="panel import-inspection" aria-labelledby="inspection-heading">
        <div className="panel-heading">
          <div className="inspection-title"><h2 id="inspection-heading">Hasil pemeriksaan</h2>
            {job && <div role="status"><JobStatus state={job.state} /></div>}
          </div>
          {job && <p className="inspection-format"><span title={job.id}>ID {job.id.slice(0, 8)}</span>
            {job.report && <span>{FORMATS[job.report.format] ?? job.report.format} · {job.report.task === 'segment' ? 'Segmentasi' : 'Deteksi'}</span>}
          </p>}
        </div>
        {detailError && <div className="inspection-body"><p className="notice failure" role="alert">{detailError}</p></div>}
        {!job && !detailError && <div className="inspection-empty">
          <span className="inspection-mark" aria-hidden="true" />
          <p role="status">{selected ? 'Memuat hasil pemeriksaan…' : 'Pilih sumber dan periksa dataset untuk melihat hasilnya.'}</p>
        </div>}
        {job?.state === 'inspecting' && <div className="inspection-empty">
          <span className="inspection-mark" aria-hidden="true" />
          <p>Membaca gambar, anotasi, dan split.</p>
        </div>}
        {job?.state === 'failed' && <div className="inspection-body">
          <p className="notice failure" role="alert">{job.error ?? 'Dataset gagal diperiksa.'}</p>
        </div>}
        {job?.report && <Inspection key={job.id} report={job.report} />}
        {job?.state === 'ready' && <form className="publish-form" onSubmit={publish}>
          <div className="form-field"><label htmlFor="dataset-name">Nama dataset</label>
            <input id="dataset-name" type="text" required maxLength={64} pattern="[A-Za-z0-9][A-Za-z0-9_\-]*"
              aria-describedby="dataset-name-note" value={name} disabled={starting || cancelling || publishing}
              onChange={event => setName(event.target.value)} />
            <p id="dataset-name-note" className="field-note">Gunakan huruf, angka, tanda hubung, atau garis bawah.</p>
          </div>
          <button className="primary-button" type="submit" disabled={starting || cancelling || publishing || !name.trim()}>
            <svg className="workspace-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7"
              strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M5 5h14m-7 3v12m-4-8 4-4 4 4" /></svg>
            {publishing ? 'Menerbitkan…' : 'Terbitkan dataset'}
          </button>
          {publishError && <p className="notice failure" role="alert">{publishError}</p>}
        </form>}
        {job?.state === 'published' && <div className="inspection-body">
          <div className="publication-actions">
            <p className="publication-result" role="status">Dataset <strong>{job.dataset?.name}</strong> terbit.</p>
            {job.dataset && <a className="workspace-button primary-button"
              href={'/preview?' + new URLSearchParams({ dataset: job.dataset.id })}>Buka augmentasi</a>}
          </div>
        </div>}
      </section>
    </div>
    <section className="panel import-history" aria-labelledby="import-history-heading">
      <div className="panel-heading"><h2 id="import-history-heading">Riwayat impor</h2>
        {jobs && jobs.length > 0 && <p>Buka kembali hasil pemeriksaan.</p>}
      </div>
      {jobsError && <p className="empty" role="alert">{jobsError}</p>}
      {!jobs && !jobsError && <p className="empty" role="status">Memuat riwayat impor…</p>}
      {jobs?.length === 0 && <p className="empty">Belum ada impor.</p>}
      {jobs && jobs.length > 0 && <table className="import-list" role="table" aria-label="Riwayat impor">
        <thead role="rowgroup"><tr role="row"><th scope="col" role="columnheader">ID impor</th><th scope="col" role="columnheader">Sumber / arsip</th>
          <th scope="col" role="columnheader">Status inspeksi</th><th scope="col" role="columnheader">Aksi</th></tr></thead>
        <tbody role="rowgroup">{jobs.map(item => <tr key={item.id} role="row">
          <th scope="row" role="rowheader"><code title={item.id}>{item.id.slice(0, 8)}</code></th>
          <td role="cell" data-label="Sumber / arsip">
            {item.report?.source_name ?? (item.report?.source_kind === 'zip' ? 'Arsip ZIP' : '—')}
            {item.dataset && <span className="import-dataset">Terbit sebagai {item.dataset.name}</span>}
          </td>
          <td role="cell"><JobStatus state={item.state} /></td>
          <td role="cell" className="import-history-actions">
            <a href={'/imports?' + new URLSearchParams({ id: item.id })} aria-current={selected === item.id ? 'true' : undefined}
              onClick={event => {
                if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
                if (publishing) { event.preventDefault(); return; }
                if (selected !== item.id) { event.preventDefault(); select(item.id, item); }
              }}>
              Lihat detail<span className="import-legend"> impor {item.id.slice(0, 8)}</span>
            </a>
            {item.dataset && <a href={'/preview?' + new URLSearchParams({ dataset: item.dataset.id })}>
              Augmentasi<span className="import-legend"> {item.dataset.name}</span>
            </a>}
          </td>
        </tr>)}</tbody>
      </table>}
    </section>
  </div>;
}
