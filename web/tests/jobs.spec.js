import { randomUUID } from 'node:crypto';
import { test, expect } from '@playwright/test';
import axe from 'axe-core';

test('publishes a dataset, fine-tunes, stops at checkpoint, resumes and downloads Detect output', async ({ page }, testInfo) => {
  test.setTimeout(90_000);
  const stamp = randomUUID().slice(0, 8);
  const dataset = 'training-' + stamp;
  const detection = 'deteksi-' + stamp;
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto('/imports');
  await page.getByLabel('Folder sumber').selectOption({ label: 'Training CVAT' });
  await page.getByRole('button', { name: 'Periksa dataset' }).click();
  await page.getByLabel('Nama dataset', { exact: true }).fill(dataset);
  await page.getByRole('button', { name: 'Terbitkan dataset' }).click();
  await expect(page.getByRole('status').filter({ hasText: 'terbit.' })).toContainText(dataset);

  await page.getByRole('link', { name: 'Buka augmentasi' }).click();
  await expect(page.getByRole('combobox', { name: 'Dataset', exact: true })).toHaveValue(dataset);
  await page.getByRole('button', { name: 'Gunakan untuk training' }).click();
  await expect(page).toHaveURL(/\/jobs\?recipe=preview/);
  await page.getByRole('combobox', { name: 'Proyek', exact: true }).selectOption({ label: 'traffic' });
  await expect(page.getByRole('combobox', { name: 'Dataset training' })).toHaveValue(dataset);
  await page.getByRole('combobox', { name: 'Jenis training' }).selectOption({ label: 'Fine-tune' });
  await page.screenshot({ path: testInfo.outputPath('training-desktop.png'), fullPage: true });
  await page.getByRole('button', { name: 'Tinjau konfigurasi' }).click();
  await expect(page.getByText(dataset, { exact: true }).last()).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('training-review.png'), fullPage: true });
  await page.getByRole('button', { name: 'Mulai training' }).click();
  await page.getByRole('link', { name: 'Buka run' }).click();
  await expect(page).toHaveURL(/\/runs\//);
  await expect(page.getByRole('progressbar', { name: 'Progres epoch training' })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('detail-berjalan-1440px.png') });
  await page.getByRole('button', { name: 'Stop setelah checkpoint' }).click();
  await page.getByRole('button', { name: 'Konfirmasi stop' }).click();
  await expect(page.getByRole('button', { name: 'Lanjutkan run' })).toBeVisible();
  await page.getByRole('button', { name: 'Lanjutkan run' }).click();
  await expect(page.getByText('Selesai', { exact: true }).first()).toBeVisible();

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/jobs');
  await page.getByRole('button', { name: 'Detect', exact: true }).click();
  await page.getByRole('combobox', { name: 'Proyek', exact: true }).selectOption({ label: 'traffic' });
  await page.getByRole('combobox', { name: 'Folder gambar' }).selectOption({ label: 'Contoh Detect' });
  await page.getByRole('spinbutton', { name: 'Ambang keyakinan (%)' }).fill('42');
  await page.getByRole('textbox', { name: 'Nama hasil' }).fill(detection);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.addScriptTag({ content: axe.source });
  const violations = await page.evaluate(async () => (await window.axe.run({
    runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] },
  })).violations.map(({ id, nodes }) => ({ id, targets: nodes.map(node => node.target) })));
  expect(violations).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('detect-mobile.png'), fullPage: true });
  await page.getByRole('button', { name: 'Tinjau konfigurasi' }).click();
  await page.getByRole('button', { name: 'Mulai Detect' }).click();
  await page.getByRole('link', { name: 'Buka run' }).click();
  await expect(page).toHaveURL(/\/runs\//);
  const download = page.waitForEvent('download');
  await page.getByRole('link', { name: /Paket CVAT/ }).click();
  expect((await download).suggestedFilename()).toBe('cvat.zip');
});

test('creates a project and uses the exact checkpoint linked from run detail', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto('/jobs?project=traffic&dataset=preview-deteksi');
  await expect(page.getByLabel('Dataset training')).toHaveValue('preview-deteksi');
  await page.getByLabel('Jenis training').selectOption('finetune');
  const reviewButton = page.getByRole('button', { name: 'Tinjau konfigurasi' });
  await expect(reviewButton).toBeEnabled();
  await page.screenshot({ path: testInfo.outputPath('training-1440px.png'), fullPage: true });

  const project = page.getByLabel('Proyek', { exact: true });
  await project.focus();
  await project.selectOption({ label: '+ Buat proyek baru…' });
  const projectDialog = page.getByRole('dialog', { name: 'Buat proyek baru' });
  await expect(projectDialog.getByLabel('Nama proyek')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(projectDialog).toBeHidden();
  await expect(project).toBeFocused();
  await expect(project).toHaveValue('traffic');
  await project.selectOption({ label: '+ Buat proyek baru…' });
  const projectName = 'stitch-' + randomUUID().slice(0, 8);
  await projectDialog.getByLabel('Nama proyek').fill(projectName);
  await projectDialog.getByRole('button', { name: 'Buat proyek' }).click();
  await expect(project).toHaveValue(projectName);
  await expect(projectDialog).toBeHidden();

  await page.goto('/');
  await page.getByRole('link', { name: 'traffic/pretrain/run_001', exact: true }).click();
  await page.getByRole('link', { name: 'Gunakan di Detect' }).click();
  const checkpoint = page.getByLabel('Checkpoint', { exact: true });
  await expect(checkpoint.locator('option:checked')).toHaveText('pretrain/run_001 · best.pt');
  await page.getByLabel('Folder gambar').selectOption({ label: 'Contoh Detect' });
  await page.getByLabel('Nama hasil').fill('hasil-stitch');
  await expect(reviewButton).toBeEnabled();
  await page.screenshot({ path: testInfo.outputPath('detect-1440px.png'), fullPage: true });

  for (const width of [1024, 768, 375]) {
    await page.setViewportSize({ width, height: 812 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
  }
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.screenshot({ path: testInfo.outputPath('detect-375px.png'), fullPage: true });
  await reviewButton.focus();
  await page.keyboard.press('Enter');
  const review = page.getByRole('dialog', { name: 'Konfirmasi Detect' });
  await expect(review.getByRole('button', { name: 'Kembali' })).toBeFocused();
  expect(await review.evaluate(element => getComputedStyle(element).transform)).toBe('none');
  await page.keyboard.press('Escape');
  await expect(reviewButton).toBeFocused();

  await page.goto('/jobs?mode=detect&project=traffic&checkpoint_run=traffic%2Ffinetune%2Frun_999');
  await expect(page.getByText(/Checkpoint dari run ini tidak tersedia/)).toBeVisible();
  await expect(checkpoint).toHaveValue('');
  await expect(reviewButton).toBeDisabled();
  await checkpoint.selectOption({ label: 'pretrain/run_001 · best.pt' });
  await expect(reviewButton).toBeEnabled();
  await expect(page).not.toHaveURL(/checkpoint_run/);
});
