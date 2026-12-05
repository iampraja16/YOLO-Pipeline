import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const api = 'http://127.0.0.1:8179';
const web = 'http://127.0.0.1:5179';
const root = fileURLToPath(new URL('../..', import.meta.url));
const frontend = fileURLToPath(new URL('..', import.meta.url));

async function waitForServer(url, child) {
  let failure;
  child.on('error', error => { failure = error; });
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (failure) throw failure;
    if (child.exitCode !== null) throw new Error(`Server exited before ${url} was ready`);
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(500) });
      await response.arrayBuffer();
      if (response.ok) return;
    } catch {
      // The listener can take a moment on a cold start.
    }
    await delay(150);
  }
  throw new Error(`Server did not become ready at ${url}`);
}

export default async function serveFixture() {
  const backend = spawn(process.env.YOLO_TEST_PYTHON || 'python', ['-m', 'tests.web_fixture', '--port', '8179', '--stop-on-stdin'], {
    cwd: root, stdio: ['pipe', 'inherit', 'inherit'],
  });
  const client = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', '5179', '--strictPort'], {
    cwd: frontend, stdio: ['ignore', 'inherit', 'inherit'], env: { ...process.env, YOLO_API_ORIGIN: api },
  });

  async function stop() {
    if (client.pid && client.exitCode === null && client.signalCode === null) {
      const closed = once(client, 'exit');
      client.kill();
      await closed;
    }
    if (backend.pid && backend.exitCode === null && backend.signalCode === null) {
      const closed = once(backend, 'exit');
      const timeout = setTimeout(() => backend.kill(), 3000);
      backend.stdin.end();
      await closed;
      clearTimeout(timeout);
    }
  }

  try {
    await Promise.all([waitForServer(api + '/api/v1/projects', backend), waitForServer(web, client)]);
    return stop;
  } catch (error) {
    await stop();
    throw error;
  }
}
