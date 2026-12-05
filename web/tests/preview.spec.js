import { test, expect } from '@playwright/test';
import axe from 'axe-core';

test('renders a recipe and forced effect using one image, then inspects it on a narrow screen', async ({ page }, testInfo) => {
  test.skip(!process.env.YOLO_WEB_PREVIEW_PYTHON, 'Set YOLO_WEB_PREVIEW_PYTHON to the training interpreter.');
  test.setTimeout(75000);
  await page.setViewportSize({ width: 1380, height: 940 });
  await page.goto('/preview');
  const dataset = page.getByRole('combobox', { name: 'Dataset', exact: true });
  const sample = page.getByRole('combobox', { name: 'Sampel train', exact: true });
  await dataset.selectOption({ label: 'preview-deteksi' });
  await expect(sample.getByRole('option', { name: 'frame-0.png' })).toHaveCount(1);
  await dataset.selectOption({ label: 'preview-deteksi' });
  await expect(sample.getByRole('option', { name: 'frame-0.png' })).toHaveCount(1);
  await sample.selectOption({ label: 'frame-0.png' });
  await page.getByRole('combobox', { name: 'Preset augmentasi', exact: true }).selectOption({ label: 'traffic-night-finetune-v1' });

  async function render(button) {
    const pending = page.waitForResponse(response =>
      response.url().endsWith('/api/v1/previews') && response.request().method() === 'POST');
    await page.getByRole('button', { name: button, exact: true }).click();
    const response = await pending;
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  }

  const recipe = await render('Coba resep');
  await expect(page.getByRole('img', { name: 'Asli', exact: true })).toBeVisible();
  await expect(page.getByRole('img', { name: 'Hasil', exact: true })).toBeVisible();
  await page.getByRole('combobox', { name: 'Transformasi', exact: true }).selectOption('motion_blur');
  const effect = await render('Coba efek');
  expect(effect.effect).toBe('motion_blur');
  expect(effect.original.image).toBe(recipe.original.image);
  expect(effect.result.image).not.toBe(effect.original.image);
  await expect(page.getByRole('img', { name: 'Hasil', exact: true })).toHaveAttribute('src', effect.result.image);
  await page.getByRole('button', { name: 'Perbesar', exact: true }).click();
  await expect(page.getByRole('button', { name: /zoom saat ini 125%/ })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('preview-desktop.png'), fullPage: true });

  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.getByRole('button', { name: 'Asli', exact: true }).click();
  await expect(page.getByRole('img', { name: 'Asli', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: /zoom saat ini 125%/ })).toBeVisible();
  await page.addScriptTag({ content: axe.source });
  const violations = await page.evaluate(async () => (await window.axe.run({
    runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa'] },
  })).violations.map(({ id, nodes }) => ({ id, elements: nodes.map(node => node.target) })));
  expect(violations).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath('preview-390px.png'), fullPage: true });
});
