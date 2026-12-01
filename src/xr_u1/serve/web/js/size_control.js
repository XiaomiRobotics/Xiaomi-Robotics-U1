/* t2i output size: an image-area tier plus an aspect ratio. The token grid (16 px per cell) is
 * derived from them exactly as xr_u1.prompts.t2i_grid() does. */
import { t, onLangChange } from './i18n.js';

const CELL = 16;
const AREAS = [
  { value: 512 * 512, label: '512×512' },
  { value: 1024 * 1024, label: '1024×1024' },
];
const DEFAULT_AREA = 1024 * 1024;
const RATIOS = [
  ['auto', null], ['1:1', [1, 1]], ['4:3', [4, 3]], ['3:4', [3, 4]], ['16:9', [16, 9]],
  ['9:16', [9, 16]], ['3:2', [3, 2]], ['2:3', [2, 3]], ['21:9', [21, 9]],
];

/* Grid (w, h) close to the ratio with 256 * w * h <= area, both sides rounded down. */
export function gridFor(area, [rw, rh]) {
  const cells = area / (CELL * CELL);
  return [Math.floor(Math.sqrt(cells * rw / rh)), Math.floor(Math.sqrt(cells * rh / rw))];
}

export class SizeControl {
  constructor({ areaHost, ratioHost, note }) {
    Object.assign(this, { areaHost, ratioHost, note });
    this.area = DEFAULT_AREA;
    this.ratio = 'auto';
    areaHost.innerHTML = AREAS.map(a => `<button type="button" role="radio" data-area="${a.value}">${a.label}</button>`).join('');
    ratioHost.innerHTML = RATIOS.map(([id, r]) => {
      const scale = r ? 18 / Math.max(...r) : 0;
      const icon = r
        ? `<span class="ratio" aria-hidden="true" style="width:${Math.round(r[0] * scale)}px;height:${Math.round(r[1] * scale)}px"></span>`
        : '<span class="ratio auto" aria-hidden="true"></span>';
      return `<button type="button" role="radio" data-ratio="${id}">${icon}<span class="ratio-name">${id}</span></button>`;
    }).join('');
    areaHost.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { this.area = Number(b.dataset.area); this.render(); }));
    ratioHost.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { this.ratio = b.dataset.ratio; this.render(); }));
    this.render();
    onLangChange(() => this.render());
  }

  set(aspectRatio = 'auto', imageArea = DEFAULT_AREA) {
    this.ratio = RATIOS.some(([id]) => id === aspectRatio) ? aspectRatio : 'auto';
    this.area = AREAS.some(a => a.value === imageArea) ? imageArea : DEFAULT_AREA;
    this.render();
  }

  render() {
    const auto = this.ratio === 'auto';
    for (const b of this.areaHost.querySelectorAll('button')) {
      const on = Number(b.dataset.area) === this.area;
      b.classList.toggle('active', on && !auto);
      b.setAttribute('aria-checked', String(on));
      b.disabled = auto;
    }
    for (const b of this.ratioHost.querySelectorAll('button')) {
      const on = b.dataset.ratio === this.ratio;
      b.classList.toggle('active', on);
      b.setAttribute('aria-checked', String(on));
    }
    this.ratioHost.querySelector('[data-ratio="auto"] .ratio-name').textContent = t('size.auto');
    if (auto) {
      this.note.textContent = t('size.auto_note');
      return;
    }
    const [gw, gh] = gridFor(this.area, RATIOS.find(([id]) => id === this.ratio)[1]);
    const tokens = gh * (gw + 1);
    this.note.textContent = t('size.note', { w: gw * CELL, h: gh * CELL, tokens: tokens.toLocaleString() })
      + t(this.area > 512 * 512 ? 'size.note_slow' : 'size.note_end');
  }

  /* Extra request fields: {} for model-chosen size, else {aspect_ratio, image_area}. */
  payload() {
    return this.ratio === 'auto' ? {} : { aspect_ratio: this.ratio, image_area: this.area };
  }
}
