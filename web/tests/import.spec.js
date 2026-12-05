import { execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { test, expect } from '@playwright/test';
import axe from 'axe-core';

function cocoZip() {
  return execFileSync('python', ['-c', `
import io, json, sys, zipfile
from PIL import Image

image = io.BytesIO()
Image.new("RGB", (20, 20), (60, 80, 120)).save(image, format="PNG")
coco = {
    "images": [{"id": i, "file_name": f"image{i}.png", "width": 20, "height": 20} for i in range(2)],
    "categories": [{"id": 9, "name": "plate"}],
    "annotations": [
        {"id": i, "image_id": i, "category_id": 9, "bbox": [2, 2, 6, 6],
         "segmentation": [[2, 2, 8, 2, 8, 8, 2, 8]], "iscrowd": 0, "area": 36}
        for i in range(2)
    ]
}
output = io.BytesIO()
with zipfile.ZipFile(output, "w") as archive:
    archive.writestr("annotations.json", json.dumps(coco))
    archive.writestr("image0.png", image.getvalue())
    archive.writestr("image1.png", image.getvalue())
    archive.writestr("padding.bin", b"x" * (4 * 1024 * 1024))
sys.stdout.buffer.write(output.getvalue())
`], { maxBuffer: 6 * 1024 * 1024 });
}

test('inspects a server folder, presents annotation and split counts, and publishes', async ({ page }, testInfo) => {
  const name = 'cvat-browser-' + randomUUID().slice(0, 8);
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto('/');
  await page.getByRole('link', { name: 'Impor dataset' }).click();
  await page.getByLabel('Folder sumber').selectOption({ label: 'CVAT contoh' });
  await page.getByRole('button', { name: 'Periksa dataset' }).click();
  await expect(page.getByLabel('Ringkasan split')).toContainText('train');
  await expect(page.getByLabel('Ringkasan split')).toContainText('val');
  await expect(page.getByRole('img', { name: /Sampel/ })).toBeVisible();
  await expect(page.locator('.sample-canvas svg rect')).toHaveCount(1);
  await page.getByLabel('Tampilkan anotasi').uncheck();
  await expect(page.locator('.sample-canvas svg rect')).toHaveCount(0);
  await page.getByLabel('Tampilkan anotasi').check();
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: testInfo.outputPath('impor-desktop.png'), fullPage: true });
  await page.setViewportSize({ width: 375, height: 812 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(375);
  await page.addScriptTag({ content: axe.source });
  const violations = await page.evaluate(async () => (await window.axe.run({
    runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] },
  })).violations.map(({ id, nodes }) => ({ id, nodes: nodes.map(node => node.target) })));
  expect(violations).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('impor-375px.png'), fullPage: true });
  await page.getByLabel('Nama dataset', { exact: true }).fill(name);
  await page.getByRole('button', { name: 'Terbitkan dataset' }).click();
  await expect(page.getByRole('status').filter({ hasText: 'terbit.' })).toContainText(name);
  await page.reload();
  await expect(page.getByRole('status').filter({ hasText: 'terbit.' })).toContainText(name);
});

test('resumes ZIP after the first PATCH response is lost and publishes COCO polygons', async ({ page }) => {
  const name = 'coco-browser-' + randomUUID().slice(0, 8);
  const zip = { name: 'coco-browser.zip', mimeType: 'application/zip', buffer: cocoZip() };
  const pattern = '**/api/v1/uploads/**';
  const offsets = [];
  let interrupted = false;
  await page.route(pattern, async route => {
    if (route.request().method() !== 'PATCH') return route.continue();
    offsets.push(Number(route.request().headers()['upload-offset']));
    if (interrupted) return route.continue();
    const response = await route.fetch();
    expect(response.status()).toBe(204);
    interrupted = true;
    await route.abort('internetdisconnected');
  });
  await page.goto('/imports');
  await page.getByRole('radio', { name: 'Unggah ZIP' }).check();
  await page.getByLabel('Berkas ZIP').setInputFiles(zip);
  await page.getByLabel('Task').selectOption('segment');
  await page.getByRole('button', { name: 'Unggah dan periksa' }).click();
  await expect(page.getByRole('alert')).toContainText('Koneksi unggahan terputus');
  await expect(page.getByRole('button', { name: 'Lanjutkan unggahan' })).toBeVisible();
  await page.reload();
  await page.getByRole('radio', { name: 'Unggah ZIP' }).check();
  await page.getByLabel('Berkas ZIP').setInputFiles(zip);
  await page.getByLabel('Task').selectOption('segment');
  await page.getByRole('button', { name: 'Unggah dan periksa' }).click();
  await expect(page.getByText('COCO Instances · Segmentasi', { exact: false })).toBeVisible();
  expect(offsets).toEqual([0, 4 * 1024 * 1024]);
  await expect(page.locator('.sample-canvas svg polygon')).toHaveCount(1);
  await page.getByText('Pemetaan kelas (1)', { exact: true }).click();
  const mapping = page.getByLabel('Pemetaan kelas', { exact: true });
  await expect(mapping.getByRole('row', { name: /plate/ })).toContainText('9');
  await page.getByLabel('Nama dataset', { exact: true }).fill(name);
  await page.getByRole('button', { name: 'Terbitkan dataset' }).click();
  await expect(page.getByRole('status').filter({ hasText: 'terbit.' })).toContainText(name);
});
