const UPLOADS = '/api/v1/uploads/';
const CHUNK = 4 * 1024 * 1024;
const TUS = { 'Tus-Resumable': '1.0.0' };
const memory = new Map<string, string>();
const fingerprints = new WeakMap<File, string>();

async function fingerprint(file: File, signal: AbortSignal): Promise<string> {
  const cached = fingerprints.get(file);
  if (cached) return cached;
  if (!crypto.subtle) throw new Error('Unggah ZIP memerlukan akses HTTPS atau localhost.');
  // Hash every chunk without holding the ZIP in browser memory.
  const hashes = new Uint8Array(Math.ceil(file.size / CHUNK) * 32);
  for (let start = 0; start < file.size; start += CHUNK) {
    signal.throwIfAborted();
    const bytes = await file.slice(start, start + CHUNK).arrayBuffer();
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    hashes.set(new Uint8Array(digest), start / CHUNK * 32);
  }
  const digest = await crypto.subtle.digest('SHA-256', hashes);
  const key = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, '0')).join('');
  const token = 'yolo-upload-v1:' + file.size + ':' + key;
  fingerprints.set(file, token);
  return token;
}

function stored(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return memory.get(key) ?? null;
  }
}

function remember(key: string, id: string) {
  memory.set(key, id);
  try { localStorage.setItem(key, id); } catch { /* Resume remains available on this page. */ }
}

function uploadId(locationHeader: string | null): string {
  const url = new URL(locationHeader ?? '', location.origin);
  const id = url.pathname.startsWith(UPLOADS) ? url.pathname.slice(UPLOADS.length) : '';
  if (!/^[A-Za-z0-9_-]+$/.test(id) || url.origin !== location.origin) {
    throw new Error('Server tidak memberikan identitas unggahan yang valid.');
  }
  return id;
}

function offset(response: Response, file: File): number {
  const value = response.headers.get('Upload-Offset');
  if (!value || !/^\d+$/.test(value) || !Number.isSafeInteger(Number(value)) || Number(value) > file.size) {
    throw new Error('Posisi unggahan dari server tidak valid.');
  }
  return Number(value);
}

function check(response: Response) {
  if (response.ok) return;
  if (response.status === 413) throw new Error('ZIP melebihi batas unggahan server.');
  if (response.status === 409) throw new Error('Posisi unggahan berubah. Lanjutkan untuk membaca posisi terbaru.');
  if (response.status === 401 || response.status === 403) throw new Error('Akses unggahan ditolak.');
  throw new Error('Unggahan gagal. Lanjutkan untuk mengirim bagian yang tersisa.');
}

export async function sendZip(file: File, signal: AbortSignal, onOffset: (bytes: number) => void): Promise<string> {
  if (!file.size) throw new Error('Berkas ZIP kosong.');
  const key = await fingerprint(file, signal);
  const request = (path: string, options: RequestInit) => fetch(path, {
    ...options,
    signal: AbortSignal.any([signal, AbortSignal.timeout(120000)]),
  });
  let id = stored(key);
  let bytes = 0;
  if (id && /^[A-Za-z0-9_-]+$/.test(id)) {
    const response = await request(UPLOADS + id, { method: 'HEAD', headers: TUS });
    if ([404, 410].includes(response.status)) {
      id = null;
    } else {
      check(response);
      if (response.headers.get('Upload-Length') !== String(file.size)) {
        throw new Error('Ukuran unggahan di server berbeda dari ZIP yang dipilih.');
      }
      bytes = offset(response, file);
    }
  } else {
    id = null;
  }
  if (!id) {
    const response = await request(UPLOADS, {
      method: 'POST', headers: { ...TUS, 'Upload-Length': String(file.size) },
    });
    check(response);
    id = uploadId(response.headers.get('Location'));
    remember(key, id);
  }
  onOffset(bytes);
  while (bytes < file.size) {
    const end = Math.min(bytes + CHUNK, file.size);
    const response = await request(UPLOADS + id, {
      method: 'PATCH',
      headers: { ...TUS, 'Content-Type': 'application/offset+octet-stream', 'Upload-Offset': String(bytes) },
      body: file.slice(bytes, end),
    });
    check(response);
    const next = offset(response, file);
    if (next !== end) throw new Error('Server mengonfirmasi jumlah byte yang berbeda. Lanjutkan untuk memeriksa posisi unggahan.');
    bytes = next;
    onOffset(bytes);
  }
  return id;
}

export async function cancelZip(file: File, signal: AbortSignal) {
  const key = await fingerprint(file, signal);
  const id = stored(key);
  if (id && /^[A-Za-z0-9_-]+$/.test(id)) {
    const response = await fetch(UPLOADS + id, { method: 'DELETE', headers: TUS, signal });
    if (response.status === 409) throw new Error('ZIP sudah diterima utuh. Lanjutkan untuk memeriksa dataset.');
    if (![404, 410].includes(response.status)) check(response);
  }
  memory.delete(key);
  try { localStorage.removeItem(key); } catch { /* Storage may be blocked by the browser. */ }
}
