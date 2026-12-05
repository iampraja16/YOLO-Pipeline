import { expect, test } from '@playwright/test';
import axe from 'axe-core';

const [pretrain, finetune, legacy] = [
  'traffic/pretrain/run_001',
  'traffic/finetune/run_001',
  'proyek-pemeriksaan-jalur-lama-dengan-nama-panjang/run_001',
];

async function checkAccessibility(page) {
  await page.addScriptTag({ content: axe.source });
  const violations = await page.evaluate(async () => (await window.axe.run({
    runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] },
  })).violations.map(({ id, nodes }) => ({ id, nodes: nodes.map(node => node.target) })));
  expect(violations).toEqual([]);
}

test('opens equal run numbers, pages logs, and downloads the selected checkpoint', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto('/');
  const first = page.getByRole('link', { name: pretrain, exact: true });
  const second = page.getByRole('link', { name: finetune, exact: true });
  const secondHref = await second.getAttribute('href');
  const legacyHref = await page.getByRole('link', { name: /pemeriksaan-jalur-lama/ }).getAttribute('href');
  await checkAccessibility(page);
  await page.screenshot({ path: testInfo.outputPath('riwayat-desktop.png') });
  await first.click();
  await expect(page.getByRole('heading', { name: pretrain, exact: true })).toBeVisible();
  await expect(page.getByLabel('Status run')).toContainText('Selesai');
  const log = page.getByLabel('Isi log worker');
  await expect(log).toContainText('Pretrain selesai');
  await expect(log).not.toContainText('Ringkasan pretrain');
  await expect(page.getByRole('region', { name: 'Ringkasan metrik' })).toContainText('0,942');
  await page.screenshot({ path: testInfo.outputPath('detail-selesai-1440px.png') });
  await log.evaluate(element => { element.scrollTop = 200; });
  await page.getByRole('button', { name: 'Muat bagian berikutnya' }).click();
  await expect(log).toContainText('Ringkasan pretrain');
  expect(await log.evaluate(element => element.scrollTop)).toBe(200);
  const [download] = await Promise.all([
    page.waitForEvent('download'), page.getByRole('link', { name: 'Unduh best.pt' }).click(),
  ]);
  expect(download.suggestedFilename()).toBe('best.pt');
  await page.reload();
  await expect(page.getByRole('heading', { name: pretrain, exact: true })).toBeVisible();
  await expect(log).not.toContainText('Ringkasan pretrain');
  await page.getByRole('button', { name: 'Ke akhir log' }).click();
  await expect(log).toContainText('Ringkasan pretrain');
  await expect(log).not.toContainText('Pretrain selesai');

  await page.goto(secondHref);
  await expect(page.getByRole('heading', { name: finetune, exact: true })).toBeVisible();
  await expect(page.getByLabel('Status run')).toContainText('Gagal');
  await expect(page.getByLabel('Status run')).toContainText('Checkpoint tidak cocok');
  await expect(page.getByLabel('Isi log worker')).toContainText('Fine-tune gagal');
  await expect(page.getByText('Belum ada artefak yang tersedia.')).toBeVisible();
  await page.goto(legacyHref);
  await expect(page.getByRole('heading', { name: legacy, exact: true })).toBeVisible();
  await expect(page.getByLabel('Isi log worker')).toContainText('Log run lama');
});

test('keeps worker status and log during an outage and recovers on retry', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('link', { name: finetune, exact: true }).click();
  await expect(page.getByLabel('Isi log worker')).toContainText('Fine-tune gagal');
  await page.route('**/api/v1/**', route => route.abort('internetdisconnected'));
  await page.getByRole('button', { name: 'Muat ulang' }).click();
  await expect(page.getByRole('alert')).toContainText('Koneksi ke server gagal');
  await expect(page.getByLabel('Status run')).toContainText('Gagal');
  await expect(page.getByLabel('Isi log worker')).toContainText('Fine-tune gagal');
  await page.unrouteAll();
  await page.getByRole('button', { name: 'Coba lagi' }).click();
  await expect(page.getByRole('alert')).toHaveCount(0);
  await page.reload();
  await expect(page.getByRole('heading', { name: finetune, exact: true })).toBeVisible();
  await expect(page.getByLabel('Isi log worker')).toContainText('Fine-tune gagal');
});

test('uses the project filter and links by keyboard at narrow width', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/');
  await expect(page.getByRole('link', { name: /pemeriksaan-jalur-lama/ })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
  const table = page.getByRole('table', { name: 'Daftar run' });
  expect(await table.evaluate(element => element.scrollWidth)).toBe(await table.evaluate(element => element.clientWidth));
  await expect(table.getByRole('rowheader')).toHaveCount(4);
  await page.screenshot({ path: testInfo.outputPath('riwayat-375px.png'), fullPage: true });
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: 'Ke konten utama' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('main')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('button', { name: 'Muat ulang' })).toBeFocused();
  await page.keyboard.press('Tab');
  const launch = page.getByRole('link', { name: 'Jalankan job' });
  await expect(launch).toBeFocused();
  expect(await launch.evaluate(element => getComputedStyle(element).transitionDuration)).toBe('0s');
  await page.keyboard.press('Tab');
  const select = page.getByLabel('Proyek', { exact: true });
  await expect(select).toBeFocused();
  expect(await select.evaluate(element => getComputedStyle(element).outlineStyle)).toBe('solid');
  await page.keyboard.press('Home');
  await page.keyboard.press('ArrowDown');
  await expect(select).toHaveValue('proyek-kosong');
  await page.keyboard.press('Tab');
  await expect(page.getByLabel('Status', { exact: true })).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('button', { name: 'Terapkan' })).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.getByText('Proyek ini belum memiliki run.')).toBeVisible();

  await page.goto('/');
  const link = page.getByRole('link', { name: /pemeriksaan-jalur-lama/ });
  await link.focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: legacy, exact: true })).toBeVisible();
  await expect(page.getByLabel('Isi log worker')).toContainText('Log run lama');
  await checkAccessibility(page);
  await page.screenshot({ path: testInfo.outputPath('detail-375px.png'), fullPage: true });
  for (const width of [375, 640, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 812 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
  }
});

test('filters by worker state and keeps the selection after refresh', async ({ page }) => {
  await page.goto('/');
  const table = page.getByRole('table', { name: 'Daftar run' });
  await expect(table.getByRole('rowheader')).toHaveCount(4);
  await page.getByLabel('Status', { exact: true }).selectOption('failed');
  await page.getByRole('button', { name: 'Terapkan' }).click();
  await expect(table.getByRole('rowheader')).toHaveCount(1);
  await expect(table.getByRole('link', { name: finetune, exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByLabel('Status', { exact: true })).toHaveValue('failed');
  await expect(table.getByRole('rowheader')).toHaveCount(1);
});
