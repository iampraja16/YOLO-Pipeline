import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent, type PointerEvent } from 'react';
import { saveTrainingRecipe } from './recipe-handoff';
import './preview.css';

type Value = number | string | boolean | number[];
type Settings = Record<string, Value>;
type Recipe = Record<string, Settings | boolean>;
type Preset = { name: string; config: Recipe };
type Setup = { items: Preset[]; defaults: Recipe; native: Recipe };
type Task = 'detect' | 'segment';
type Entry = { id: string; name: string; task?: Task };
type Frame = {
  image: string; width: number; height: number;
  annotations: { class_id: number; coordinates: number[] }[];
};
type Render = {
  revision: number; original: Frame; result: Frame; sources: string[];
  names?: string[]; task?: Task; changed?: boolean; mosaic_closed?: boolean;
};
type Draft = {
  dataset: string; sample: string; task: Task; preset: string; config: Recipe | null;
  effect: string; seed: number; imgsz: number; epoch: number; epochs: number;
};

const draftKey = 'yolo-augmentation-draft';
const initialDraft: Draft = {
  dataset: '', sample: '', task: 'detect', preset: 'native', config: null,
  effect: '', seed: 42, imgsz: 640, epoch: 0, epochs: 100,
};
const groupNames: Record<string, string> = {
  geometric: 'Geometri', brightness_contrast: 'Cahaya & kontras', hue_saturation_value: 'Warna',
  gaussian_noise: 'Noise Gaussian', gaussian_blur: 'Gaussian blur', motion_blur: 'Motion blur',
  defocus_blur: 'Defocus', jpeg_compression: 'Kompresi JPEG', downscale: 'Downscale',
  sharpen: 'Ketajaman', shadow: 'Bayangan', rain: 'Hujan', fog: 'Kabut', sun_flare: 'Sorot cahaya',
  rotation: 'Rotasi (°)', translation: 'Geser', scale_range: 'Skala', fliplr: 'Balik horizontal',
  flipud: 'Balik vertikal', close_mosaic: 'Epoch penutup Mosaic', p: 'Probabilitas', mosaic: 'Mosaic',
  mixup: 'MixUp', cutmix: 'CutMix', copy_paste: 'Copy-paste', blur_limit: 'Kernel (px)',
  hsv_h: 'Rona HSV', hsv_s: 'Saturasi HSV', hsv_v: 'Kecerahan HSV', enabled: 'Aktif', allow_shifted: 'Izinkan pergeseran',
};
const mixing = ['mosaic', 'mixup', 'cutmix', 'copy_paste'];
const probability = ['p', 'fliplr', 'flipud', ...mixing];
const nameOf = (value: string) => groupNames[value] ?? value[0].toUpperCase() + value.slice(1).replaceAll('_', ' ');
const show = (field: string, value: Value | undefined) => {
  if (value === undefined) return '—';
  if (typeof value === 'boolean') return value ? 'Aktif' : 'Nonaktif';
  if (typeof value === 'number' && probability.includes(field)) return Math.round(value * 10000) / 100 + '%';
  return Array.isArray(value) ? value.join('–') : String(value);
};
const options = (recipe: Recipe, group: string): Settings => {
  const value = recipe[group];
  return typeof value === 'object' ? value : {};
};

const paths = {
  image: 'M4 4h16v16H4z M4 16l5-5 3 3 3-3 5 5 M15 8h.01',
  eye: 'M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6-10-6-10-6z M15 12a3 3 0 1 0-6 0 3 3 0 0 0 6 0z',
  plus: 'M12 5v14 M5 12h14',
  minus: 'M5 12h14',
  fit: 'M8 4H4v4 M16 4h4v4 M4 16v4h4 M20 16v4h-4',
  shuffle: 'M3 6h3c4 0 6 12 11 12h4 M17 14l4 4-4 4 M3 18h3c1.5 0 2.6-1.6 3.7-3.5 M14 9.4c.9-2 1.8-3.4 3-3.4h4 M17 2l4 4-4 4',
  science: 'M9 3h6 M10 3v7L4 20h16l-6-10V3 M7 15h10',
  layers: 'm12 3 9 5-9 5-9-5 9-5z M3 12l9 5 9-5 M3 16l9 5 9-5',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  check: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0z M7 12l3 3 7-7',
  save: 'M4 4h13l3 3v13H4z M8 4v6h8V4 M8 20v-6h8v6',
};

function Icon({ name }: { name: keyof typeof paths }) {
  return <svg className="preview-icon" aria-hidden="true" viewBox="0 0 24 24" fill="none"
    stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>;
}

function initial(): Draft {
  let saved = initialDraft;
  try { saved = { ...initialDraft, ...JSON.parse(localStorage.getItem(draftKey) ?? '{}') }; } catch { /* A browser can block storage. */ }
  const params = new URLSearchParams(location.search);
  const dataset = params.get('dataset');
  const task = params.get('task');
  return { ...saved, ...(dataset && dataset !== saved.dataset ? { dataset, sample: '' } : {}),
    ...(task === 'detect' || task === 'segment' ? { task } : {}) };
}

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api/v1' + url, init);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw Error(typeof body.detail === 'string' ? body.detail : 'Permintaan gagal. Coba lagi.');
  return body;
}

function numberOr(item: string, fallback: number): number {
  const number = Number(item);
  return Number.isFinite(number) ? number : fallback;
}

function Parameter({ name, value, previous, onChange }: {
  name: string; value: Value; previous?: Value; onChange: (value: Value) => void;
}) {
  if (typeof value === 'boolean') {
    return <label className="preview-toggle"><input type="checkbox" checked={value} onChange={event => onChange(event.target.checked)} />{nameOf(name)}</label>;
  }
  if (typeof value === 'string') {
    if (name === 'rain_type') {
      return <label className="preview-field">{nameOf(name)}<select value={value} onChange={event => onChange(event.target.value)}>
        {['drizzle', 'heavy', 'torrential', 'default'].map(item => <option key={item}>{item}</option>)}
      </select></label>;
    }
    return <label className="preview-field">{nameOf(name)}<input value={value} onChange={event => onChange(event.target.value)} /></label>;
  }
  const percent = probability.includes(name);
  const renderNumber = (number: number, label: string, apply: (next: number) => void) =>
    <input key={label} aria-label={label} type="number" step="any" min={percent ? 0 : undefined} max={percent ? 100 : undefined}
      value={percent ? Number((number * 100).toFixed(6)) : number}
      onChange={event => { if (event.target.value) apply(numberOr(event.target.value, number) / (percent ? 100 : 1)); }} />;
  if (Array.isArray(value)) {
    return <fieldset className="preview-range"><legend>{nameOf(name)}</legend>
      <div>{value.map((number, index) => {
        const bound = value.length === 2 ? (index === 0 ? 'Minimum' : 'Maksimum') : 'Nilai ' + (index + 1);
        return <label className="preview-field" key={bound}>{bound}
          {renderNumber(number, `${nameOf(name)} ${bound.toLocaleLowerCase('id')}`,
            next => onChange(value.map((current, item) => item === index ? next : current)))}
        </label>;
      })}</div>
    </fieldset>;
  }
  const label = nameOf(name) + (percent ? ' (%)' : '');
  return <label className="preview-field"><span className="preview-parameter-label">{label}
    {percent && typeof previous === 'number' && previous !== value &&
      <small>{show(name, previous)} → {show(name, value)}</small>}</span>
    {renderNumber(value, label, onChange)}
  </label>;
}

type Position = { x: number; y: number };
const center = { x: 0, y: 0 };

function Picture({ frame, label, detail, effect, classes, task, overlay, zoom, position, onMove, active }: {
  frame: Frame; label: string; classes: string[]; task: Task; overlay: boolean; zoom: number;
  position: Position; onMove: (position: Position) => void; active: boolean; detail: string; effect?: boolean;
}) {
  const drag = useRef<{ pointer: number; x: number; y: number; prior: Position } | undefined>(undefined);
  function begin(event: PointerEvent<HTMLDivElement>) {
    if (zoom === 1 || event.button !== 0) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY, prior: position };
  }
  function move(event: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    if (start?.pointer !== event.pointerId) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    onMove({ x: start.prior.x + (event.clientX - start.x) / bounds.width * 100,
      y: start.prior.y + (event.clientY - start.y) / bounds.height * 100 });
  }
  function keys(event: KeyboardEvent<HTMLDivElement>) {
    if (zoom === 1) return;
    const delta: Record<string, Position> = {
      ArrowLeft: { x: -4, y: 0 }, ArrowRight: { x: 4, y: 0 }, ArrowUp: { x: 0, y: -4 }, ArrowDown: { x: 0, y: 4 },
    };
    const shift = delta[event.key];
    if (!shift) return;
    event.preventDefault();
    onMove({ x: position.x + shift.x, y: position.y + shift.y });
  }
  return <figure className="preview-picture" data-active={active}>
    <figcaption><strong>{label}</strong>{effect && <span className="preview-effect-badge"><Icon name="science" /> Coba efek</span>}
      <small title={`${frame.annotations.length} objek`}>{frame.width} × {frame.height} px · {detail}</small></figcaption>
    <div className="preview-frame" data-zoomed={zoom > 1} onPointerDown={begin} onPointerMove={move}
      onLostPointerCapture={() => { drag.current = undefined; }} onKeyDown={keys}
      tabIndex={zoom > 1 ? 0 : undefined} role={zoom > 1 ? 'group' : undefined}
      aria-label={zoom > 1 ? label + ', geser gambar dengan tombol panah' : undefined}>
      <div className="preview-frame-fit" style={{ width: `min(100cqw, ${frame.width / frame.height * 100}cqh)`,
        transform: `translate(${position.x}cqw, ${position.y}cqh) scale(${zoom})` }}>
        <img src={frame.image} width={frame.width} height={frame.height} alt={label} draggable={false} />
        {overlay && <svg aria-hidden="true" viewBox={`0 0 ${frame.width} ${frame.height}`}>
          {frame.annotations.map(({ class_id, coordinates }, index) => {
            const color = class_id === 0 ? 'var(--annotation-plate, #22c55e)' : class_id === 1
              ? 'var(--annotation-secondary, #f59e0b)' : `hsl(${(78 + class_id * 137.5) % 360} 95% 66%)`;
            const [x, y, w, h] = coordinates;
            const left = task === 'detect' ? (x - w / 2) * frame.width : Math.min(...coordinates.filter((_, vertex) => vertex % 2 === 0)) * frame.width;
            const top = task === 'detect' ? (y - h / 2) * frame.height : Math.min(...coordinates.filter((_, vertex) => vertex % 2 === 1)) * frame.height;
            return <g key={index}>
              {task === 'detect' ? <rect x={left} y={top} width={w * frame.width} height={h * frame.height} stroke={color} />
                : <polygon stroke={color} points={coordinates.map((value, i) => value * (i % 2 ? frame.height : frame.width)).join(' ')} />}
              <text x={left} y={Math.max(frame.height * .032, top - 2)} fill={color} fontSize={frame.height * .029}>
                {classes[class_id] ?? String(class_id)}
              </text>
            </g>;
          })}
        </svg>}
      </div>
    </div>
  </figure>;
}

export function Preview() {
  const [draft, setDraft] = useState(initial);
  const [catalog, setCatalog] = useState<{ datasets: Entry[]; setup: Setup }>();
  const [samples, setSamples] = useState<Entry[]>([]);
  const [search, setSearch] = useState('');
  const [retry, setRetry] = useState(0);
  const [loadError, setLoadError] = useState('');
  const [sampleError, setSampleError] = useState('');
  const [renderError, setRenderError] = useState('');
  const [image, setImage] = useState<{ output: Render; identity: string; effect?: string; task: Task; seed: number }>();
  const [busy, setBusy] = useState(false);
  const [overlay, setOverlay] = useState(true);
  const [view, setView] = useState<'original' | 'result'>('result');
  const [zoom, setZoom] = useState(1);
  const [position, setPosition] = useState(center);
  const [presetName, setPresetName] = useState('');
  const [saving, setSaving] = useState(false);
  const [saveStatus, setSaveStatus] = useState('');
  const request = useRef<AbortController | undefined>(undefined);
  const revision = useRef(0);

  const identity = JSON.stringify({ ...draft, effect: '' });
  const latest = useRef(identity);
  latest.current = identity;

  useEffect(() => {
    try { localStorage.setItem(draftKey, JSON.stringify(draft)); } catch { /* A browser can block storage. */ }
  }, [draft]);

  useEffect(() => {
    const controller = new AbortController();
    const init = { signal: controller.signal };
    setLoadError('');
    Promise.all([api<{ items: Entry[] }>('/datasets', init), api<Setup>('/presets', init)]).then(([data, setup]) => {
      if (controller.signal.aborted) return;
      setCatalog({ datasets: data.items, setup });
      setDraft(current => {
        const linked = data.items.find(item => item.id === current.dataset);
        const dataset = linked ?? data.items[0];
        return { ...current, dataset: dataset?.id ?? '', task: dataset?.task ?? current.task,
          sample: linked ? current.sample : '' };
      });
    }).catch(error => { if (!controller.signal.aborted) setLoadError(error.message); });
    return () => controller.abort();
  }, [retry]);

  useEffect(() => {
    if (!draft.dataset) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api<{ items: Entry[] }>('/datasets/' + encodeURIComponent(draft.dataset) + '/samples?' + new URLSearchParams({ q: search }),
        { signal: controller.signal }).then(data => {
        if (controller.signal.aborted) return;
        setSamples(data.items);
        setSampleError('');
        setDraft(current => ({ ...current, sample: data.items.some(item => item.id === current.sample)
          ? current.sample : data.items[0]?.id ?? '' }));
      }).catch(error => { if (!controller.signal.aborted) setSampleError(error.message); });
    }, 140);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [draft.dataset, search, retry]);

  useEffect(() => () => request.current?.abort(), []);

  const preset = catalog?.setup.items.find(item => item.name === draft.preset);
  const base = preset?.config ?? (draft.preset === 'custom' ? catalog?.setup.defaults : catalog?.setup.native);
  const recipe = draft.config ?? base ?? {};
  const editable = draft.preset !== 'native';
  const geometry = options(recipe, 'geometric');
  const effects = [
    ...Object.keys(recipe).filter(key => key !== 'geometric' && typeof recipe[key] === 'object'),
    ...Object.keys(geometry).filter(key => key !== 'close_mosaic'),
  ];
  const preferred = editable ? 'motion_blur' : 'mosaic';
  const selected = effects.includes(draft.effect) ? draft.effect : (effects.includes(preferred) ? preferred : effects[0]);
  const group = selected in geometry ? 'geometric' : selected ?? '';
  const configured = options(recipe, group);
  const groupDefaults = options(catalog?.setup.defaults ?? {}, group);
  const originalGroup = options(base ?? {}, group);
  const settings = Object.keys(configured).length === 1 && configured.enabled === false
    ? { ...groupDefaults, ...configured } : configured;
  const parameters = Object.entries(settings).filter(([key]) => key !== 'enabled' &&
    (group !== 'geometric' || key === selected || (selected === 'mosaic' && key === 'close_mosaic')))
    .sort(([left], [right]) => Number(right === 'p') - Number(left === 'p'));
  const differences = Object.entries(recipe).flatMap(([key, value]) => {
    const before = base?.[key];
    if (typeof value === 'boolean') return value === before ? [] : [{
      label: nameOf(key), before: show(key, typeof before === 'boolean' ? before : undefined), after: show(key, value),
    }];
    const from = typeof before === 'object' ? before : {};
    return Object.entries(value).filter(([field, current]) => JSON.stringify(current) !== JSON.stringify(from[field]))
      .map(([field, current]) => ({
        label: nameOf(key) + ' · ' + nameOf(field), before: show(field, from[field]), after: show(field, current),
      }));
  });

  function patch(changes: Partial<Draft>) { setDraft(current => ({ ...current, ...changes })); }
  function update(group: string, parameter: string, value: Value) {
    patch({ config: { ...recipe, [group]: { ...settings, [parameter]: value } } });
  }
  function chooseDataset(id: string) {
    if (id === draft.dataset) return;
    setSearch('');
    setSamples([]);
    setSampleError('');
    setZoom(1);
    setPosition(center);
    const task = catalog?.datasets.find(item => item.id === id)?.task;
    patch({ dataset: id, sample: '', ...(task ? { task } : {}) });
  }

  async function render(effect?: string, newSeed?: number) {
    if (!draft.dataset || !draft.sample) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    const current = ++revision.current;
    const seed = newSeed ?? draft.seed;
    const submitted = JSON.stringify({ ...draft, effect: '', seed });
    setBusy(true);
    setRenderError('');
    try {
      const output = await api<Render>('/previews', {
        method: 'POST', signal: AbortSignal.any([controller.signal, AbortSignal.timeout(120000)]),
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: draft.dataset, sample: draft.sample, task: draft.task, seed,
          imgsz: draft.imgsz, epoch: draft.epoch, epochs: draft.epochs, effect, revision: current,
          selection: !editable ? { mode: 'ultralytics' }
            : draft.config || !preset ? { mode: 'custom', config: recipe } : { mode: 'preset', name: preset.name },
        }),
      });
      if (!controller.signal.aborted && current === revision.current && latest.current === submitted && output.revision === current) {
        setImage({ output, identity: submitted, effect, task: draft.task, seed });
      }
    } catch (error) {
      if (!controller.signal.aborted && latest.current === submitted) setRenderError(error instanceof Error ? error.message : 'Pratinjau gagal.');
    } finally {
      if (!controller.signal.aborted && current === revision.current) setBusy(false);
    }
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const submitted = identity;
    setSaving(true);
    setSaveStatus('');
    try {
      const newPreset = await api<Preset>('/presets', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: presetName.trim(), config: recipe }), signal: AbortSignal.timeout(15000),
      });
      setCatalog(current => current && { ...current, setup: { ...current.setup, items: [...current.setup.items, newPreset] } });
      if (latest.current === submitted) patch({ preset: newPreset.name, config: null });
      setPresetName('');
      setSaveStatus('Preset tersimpan.');
    } catch (error) {
      setSaveStatus(error instanceof Error ? error.message : 'Preset gagal disimpan.');
    } finally {
      setSaving(false);
    }
  }

  function useInTraining() {
    try {
      saveTrainingRecipe({
        dataset: draft.dataset, task: draft.task, imgsz: draft.imgsz, seed: draft.seed,
        changes: differences,
        name: !editable ? 'Ultralytics bawaan' : draft.config ? `Kustom · ${preset?.name ?? 'Studio'}` : preset?.name ?? 'Kustom',
        selection: !editable ? { mode: 'ultralytics' }
          : draft.config || !preset ? { mode: 'custom', config: recipe } : { mode: 'preset', name: preset.name },
      });
      location.assign('/jobs?recipe=preview');
    } catch {
      setRenderError('Browser tidak dapat menyimpan resep untuk training.');
    }
  }

  function changeZoom(value: number) {
    setZoom(value);
    if (value === 1) setPosition(center);
  }
  function roll() {
    const next = crypto.getRandomValues(new Uint32Array(1))[0];
    patch({ seed: next });
    void render(image?.effect, next);
  }
  const stale = image && image.identity !== identity;
  const rendered = image?.output;
  const canRender = Boolean(catalog && draft.dataset && draft.sample);
  const datasetName = catalog?.datasets.find(item => item.id === draft.dataset)?.name;
  const sampleName = samples.find(item => item.id === draft.sample)?.name;
  const recipeMode = draft.preset === 'native' ? 'native' : draft.preset === 'custom' ? 'custom' : 'preset';
  const recipeName = preset?.name ?? (editable ? 'Kustom' : 'Ultralytics bawaan');
  const effectActive = selected && (group === 'geometric'
    ? (Array.isArray(geometry[selected]) ? JSON.stringify(geometry[selected]) !== '[1,1]' : Number(geometry[selected]) !== 0)
    : configured.enabled !== false && configured.p !== 0);

  return <div className="preview-workspace">
    <header className="page-heading preview-heading">
      <div className="preview-heading-copy">
        <h1>Studio augmentasi</h1>
        <p className="preview-heading-intro">Uji efek transformasi pada sampel dataset sebelum diterapkan ke draf training.</p>
        {datasetName && <p className="preview-heading-context">{[datasetName, sampleName, `seed ${draft.seed}`].filter(Boolean).join(' · ')}</p>}
      </div>
      <div className="preview-sources">
        <label className="preview-field">Dataset<select value={draft.dataset} onChange={event => chooseDataset(event.target.value)}>
          {(!catalog?.datasets.length || !draft.dataset) && <option value="">Pilih dataset</option>}
          {catalog?.datasets.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}
        </select></label>
        <label className="preview-field">Sampel train<select value={draft.sample} onChange={event => {
          setZoom(1); setPosition(center); patch({ sample: event.target.value });
        }}>
          {!samples.length && <option value="">Pilih sampel</option>}
          {samples.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}
        </select></label>
        <label className="preview-field">Seed<input type="number" min="0" max="4294967295" value={draft.seed}
          onChange={event => patch({ seed: numberOr(event.target.value, 42) })} /></label>
        <button type="button" title="Acak seed dan render ulang" disabled={!canRender} onClick={roll}>
          <Icon name="shuffle" /> Acak ulang
        </button>
        <details className="preview-search"><summary>Cari sampel{search && ` · ${search}`}</summary>
          <label className="preview-field">Nama berkas<input maxLength={100} type="search" value={search} onChange={event => setSearch(event.target.value)} /></label>
        </details>
      </div>
    </header>

    {loadError && <div className="notice failure" role="alert">{loadError} <button type="button" onClick={() => setRetry(retry + 1)}>Coba lagi</button></div>}
    {sampleError && <p className="notice failure" role="alert">{sampleError}</p>}
    <div className="preview-layout">
      <section className="preview-stage panel" aria-label="Inspeksi citra">
        <div className="preview-toolrail">
          <div className="preview-mobile-toggle" role="group" aria-label="Pilih gambar">
            <button type="button" aria-pressed={view === 'original'} onClick={() => setView('original')}>Asli</button>
            <button type="button" aria-pressed={view === 'result'} onClick={() => setView('result')}>Hasil</button>
          </div>
          <label className="preview-annotation preview-toggle">
            <input type="checkbox" aria-label="Tampilkan anotasi" checked={overlay} onChange={event => setOverlay(event.target.checked)} disabled={!rendered} />
            <span>Tampilkan anotasi{Boolean(rendered?.names?.length) && ` (${rendered?.names?.length} kelas)`}</span>
          </label>
          <div className="preview-tools" role="group" aria-label="Alat inspeksi">
            <button className="preview-annotation-mobile" type="button" title="Anotasi" aria-label="Anotasi" aria-pressed={overlay}
              onClick={() => setOverlay(!overlay)} disabled={!rendered}><Icon name="eye" /></button>
            <span className="preview-zoom" aria-hidden="true">{zoom * 100}%<span> · Sinkron</span></span>
            <button type="button" title="Perkecil" aria-label="Perkecil" onClick={() => changeZoom(Math.max(1, zoom - .25))}
              disabled={zoom <= 1}><Icon name="minus" /></button>
            <button type="button" title="Perbesar" aria-label="Perbesar" onClick={() => changeZoom(Math.min(4, zoom + .25))}
              disabled={!rendered || zoom >= 4}><Icon name="plus" /></button>
            <button className="preview-reset" type="button" title="Reset zoom" aria-label={`Reset zoom, zoom saat ini ${zoom * 100}%`}
              onClick={() => changeZoom(1)} disabled={!rendered}><Icon name="fit" /><span>Reset zoom</span></button>
          </div>
        </div>
        <div className="preview-canvas" aria-busy={busy}>
          {rendered && image ? <div className="preview-compare" key={rendered.revision}>
            <Picture frame={rendered.original} label="Asli" detail="train" classes={rendered.names ?? []} task={image.task}
              overlay={overlay} zoom={zoom} position={position} onMove={move} active={view === 'original'} />
            <Picture frame={rendered.result} label="Hasil" detail={`seed ${image.seed}`} effect={Boolean(image.effect)} classes={rendered.names ?? []} task={image.task}
              overlay={overlay} zoom={zoom} position={position} onMove={move} active={view === 'result'} />
          </div> : <div className="preview-placeholder"><Icon name="image" />
            <span>{busy ? 'Merender gambar…' : loadError ? 'Katalog tidak dapat dimuat.' : !catalog ? 'Memuat katalog…'
              : canRender ? 'Pilih Coba resep atau Coba efek untuk mulai membandingkan.'
                : catalog.datasets.length === 0 ? 'Impor dataset untuk memulai.' : 'Pilih dataset dan sampel.'}</span>
            {catalog?.datasets.length === 0 && <a href="/imports">Impor dataset</a>}
          </div>}
        </div>
        <footer className="preview-stage-footer" data-status={busy ? 'busy' : stale ? 'stale' : rendered ? 'ready' : undefined}>
          <span role="status">{rendered && !busy && !stale && <Icon name="check" />}{busy ? 'Merender gambar…' : stale ? 'Hasil draf sebelumnya'
            : rendered ? [image?.effect ? 'Coba efek · ' + nameOf(image.effect) : 'Coba resep · seed ' + image?.seed,
              rendered.mosaic_closed ? 'Mosaic nonaktif pada epoch ini' : rendered.changed === false ? 'Gambar tidak berubah' : ''].filter(Boolean).join(' · ')
              : 'Menunggu render'}</span>
          {rendered && rendered.sources.length > 1 &&
            <details><summary>{rendered.sources.length} sumber</summary><ul>{rendered.sources.map((item, index) => <li key={index}>{item}</li>)}</ul></details>}
        </footer>
        {renderError && <p className="notice failure" role="alert">{renderError}</p>}
      </section>

      <aside className="preview-recipe panel" aria-label="Resep augmentasi">
        <details className="preview-recipe-section" open>
          <summary className="preview-recipe-title">
            <span><strong>Resep</strong><small>Asal: {recipeName}</small></span>
            {differences.length > 0 && <span className="preview-draft-badge">Draf diubah</span>}
          </summary>
          <div className="preview-recipe-controls">
            <div className="preview-mode" role="group" aria-label="Mode resep">
              <button type="button" aria-pressed={recipeMode === 'native'} onClick={() => {
                if (recipeMode !== 'native') patch({ preset: 'native', config: null });
              }}>Bawaan</button>
              <button type="button" aria-pressed={recipeMode === 'preset'} disabled={!catalog?.setup.items.length} onClick={() => {
                if (recipeMode !== 'preset' && catalog?.setup.items[0]) patch({ preset: catalog.setup.items[0].name, config: null });
              }}>Preset</button>
              <button type="button" aria-pressed={recipeMode === 'custom'} onClick={() => {
                if (recipeMode !== 'custom') patch({ preset: 'custom', config: null });
              }}>Kustom</button>
            </div>
            <label className="preview-field">Preset augmentasi<select value={preset?.name ?? ''}
              onChange={event => patch({ preset: event.target.value, config: null })}>
              <option value="" disabled>Pilih preset</option>
              {catalog?.setup.items.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select></label>
            {editable && <label className="preview-toggle"><input type="checkbox" checked={recipe.enabled !== false}
              onChange={event => patch({ config: { ...recipe, enabled: event.target.checked } })} /> Aktifkan augmentasi</label>}
            <label className="preview-field">Transformasi<select value={selected ?? ''} onChange={event => patch({ effect: event.target.value })}>
              {!effects.length && <option value="">Pilih transformasi</option>}
              {effects.map(key => {
                const settings = options(recipe, key);
                const on = key in geometry ? (Array.isArray(geometry[key])
                  ? JSON.stringify(geometry[key]) !== '[1,1]' : Number(geometry[key]) !== 0) : settings.enabled !== false && settings.p !== 0;
                return <option key={key} value={key}>{nameOf(key)}{on ? '' : ' · nonaktif'}</option>;
              })}
            </select></label>
            {selected && <fieldset className="preview-parameters" disabled={!editable} aria-label={nameOf(selected)}>
              <div className="preview-effect-heading">
                {group === 'geometric' ? <strong>{nameOf(selected)}</strong> : <label className="preview-toggle">
                  <input type="checkbox" checked={configured.enabled !== false} aria-label={`Aktifkan ${nameOf(selected)}`}
                    onChange={event => update(group, 'enabled', event.target.checked)} />{nameOf(selected)}</label>}
                <span data-active={Boolean(effectActive)}>{effectActive ? 'Aktif' : 'Nonaktif'}</span>
              </div>
              {parameters.map(([key, val]) => <Parameter key={group + ':' + key} name={key} value={val}
                previous={originalGroup[key]} onChange={value => update(group, key, value)} />)}
            </fieldset>}
            {!editable && selected && <p className="field-note">Pilih preset atau Kustom untuk mengubah parameter.</p>}
            <details className="preview-advanced">
              <summary>Pengaturan lanjutan</summary>
              <div>
                <label className="preview-field">Task<select value={draft.task} onChange={event => patch({ task: event.target.value as Task })}>
                  <option value="detect">Deteksi</option><option value="segment">Segmentasi</option>
                </select></label>
                <label className="preview-field">Ukuran (px)<input type="number" min="32" max="1280" step="32" value={draft.imgsz}
                  onChange={event => patch({ imgsz: numberOr(event.target.value, 640) })} /></label>
                <label className="preview-field">Epoch saat ini<input type="number" min="0" max={draft.epochs - 1} value={draft.epoch}
                  onChange={event => patch({ epoch: numberOr(event.target.value, 0) })} /></label>
                <label className="preview-field">Total epoch<input type="number" min="1" value={draft.epochs}
                  onChange={event => patch({ epochs: numberOr(event.target.value, 100) })} /></label>
              </div>
            </details>
            <div className="preview-run-actions">
              <button type="button" disabled={!canRender || !selected}
                title="Paksa satu transformasi untuk membandingkan dampaknya" onClick={() => void render(selected)}>
                <Icon name="science" /> Coba efek
              </button>
              <button type="button" disabled={!canRender} onClick={() => void render()}
                title="Render mengikuti probabilitas dalam resep"><Icon name="layers" /> Coba resep</button>
            </div>
          </div>
        </details>
        <div className="preview-handoff">
          <button className="primary-button" type="button" disabled={!canRender} onClick={useInTraining}>
            <Icon name="arrow" /> Gunakan untuk training
          </button>
          {editable && <details className="preview-advanced">
            <summary>Simpan sebagai preset baru{differences.length ? ' · ' + differences.length + ' perubahan' : ''}</summary>
            {differences.length > 0 && <ul>{differences.map(item => <li key={item.label}>
              {item.label} <small>{item.before} → {item.after}</small>
            </li>)}</ul>}
            <form onSubmit={save}>
              <label className="preview-field">Nama preset baru<input value={presetName} maxLength={64} required
                pattern="[A-Za-z0-9_\-]+" onChange={event => setPresetName(event.target.value)} /></label>
              <button type="submit" title="Simpan preset baru" aria-label="Simpan preset baru" disabled={saving || !presetName.trim()}><Icon name="save" /></button>
            </form>
            {saveStatus && <p role="status">{saveStatus}</p>}
          </details>}
        </div>
      </aside>
    </div>
  </div>;

  function move(next: Position) {
    const limit = (zoom - 1) * 50;
    const clamp = (value: number) => Math.max(-limit, Math.min(limit, value));
    setPosition({ x: clamp(next.x), y: clamp(next.y) });
  }
}
