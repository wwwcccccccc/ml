const fs = require('fs');
const {
  ensureDir,
  projectPath,
  readCsv,
  readJson,
  formatNumber
} = require('./lib/utils');

const MODEL_LABELS = {
  lstm: 'LSTM',
  transformer: 'Transformer',
  cnn_transformer: 'CNN-Transformer'
};

const COLORS = {
  GroundTruth: '#111827',
  lstm: '#2563eb',
  transformer: '#dc2626',
  cnn_transformer: '#059669'
};

function pointsFor(values, minY, maxY, width, height, margin) {
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const denom = Math.max(maxY - minY, 1e-8);
  return values
    .map((value, idx) => {
      const x = margin.left + (idx / Math.max(values.length - 1, 1)) * plotW;
      const y = margin.top + (1 - (value - minY) / denom) * plotH;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(' ');
}

function axisTicks(minY, maxY, count = 5) {
  const ticks = [];
  for (let i = 0; i < count; i += 1) {
    ticks.push(minY + ((maxY - minY) * i) / (count - 1));
  }
  return ticks;
}

function renderComparisonSvg(horizon, predictionFiles) {
  const width = 1120;
  const height = 560;
  const margin = { left: 72, right: 32, top: 36, bottom: 70 };
  const series = predictionFiles.map((file) => readJson(file));
  if (!series.length) throw new Error(`No prediction files for horizon ${horizon}.`);
  const groundTruth = series[0].groundTruth;
  const allValues = [...groundTruth, ...series.flatMap((item) => item.prediction)];
  const minY = Math.min(...allValues) * 0.94;
  const maxY = Math.max(...allValues) * 1.06;
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const ticks = axisTicks(minY, maxY);
  const xTicks = [0, Math.floor((horizon - 1) / 4), Math.floor((horizon - 1) / 2), Math.floor(((horizon - 1) * 3) / 4), horizon - 1];

  const yAxis = ticks
    .map((tick) => {
      const y = margin.top + (1 - (tick - minY) / (maxY - minY)) * plotH;
      return `
        <line x1="${margin.left}" y1="${y.toFixed(2)}" x2="${width - margin.right}" y2="${y.toFixed(
        2
      )}" stroke="#e5e7eb"/>
        <text x="${margin.left - 10}" y="${(y + 4).toFixed(2)}" text-anchor="end" font-size="12" fill="#4b5563">${formatNumber(
        tick,
        0
      )}</text>`;
    })
    .join('\n');

  const xAxis = xTicks
    .map((tick) => {
      const x = margin.left + (tick / Math.max(horizon - 1, 1)) * plotW;
      return `
        <line x1="${x.toFixed(2)}" y1="${height - margin.bottom}" x2="${x.toFixed(2)}" y2="${height -
        margin.bottom +
        6}" stroke="#6b7280"/>
        <text x="${x.toFixed(2)}" y="${height - margin.bottom + 24}" text-anchor="middle" font-size="12" fill="#4b5563">day ${
        tick + 1
      }</text>`;
    })
    .join('\n');

  const truthLine = `<polyline points="${pointsFor(groundTruth, minY, maxY, width, height, margin)}" fill="none" stroke="${
    COLORS.GroundTruth
  }" stroke-width="2.6"/>`;
  const predLines = series
    .map(
      (item) =>
        `<polyline points="${pointsFor(item.prediction, minY, maxY, width, height, margin)}" fill="none" stroke="${
          COLORS[item.model]
        }" stroke-width="2" opacity="0.92"/>`
    )
    .join('\n');

  const legendItems = [
    ['Ground Truth', COLORS.GroundTruth],
    ...series.map((item) => [MODEL_LABELS[item.model], COLORS[item.model]])
  ];
  const legend = legendItems
    .map((item, idx) => {
      const x = margin.left + idx * 190;
      return `
        <line x1="${x}" y1="522" x2="${x + 30}" y2="522" stroke="${item[1]}" stroke-width="3"/>
        <text x="${x + 38}" y="526" font-size="13" fill="#111827">${item[0]}</text>`;
    })
    .join('\n');

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="${margin.left}" y="24" font-size="18" font-weight="700" fill="#111827">${horizon}-day Forecast: Prediction vs Ground Truth</text>
  ${yAxis}
  ${xAxis}
  <line x1="${margin.left}" y1="${height - margin.bottom}" x2="${width - margin.right}" y2="${height -
    margin.bottom}" stroke="#374151"/>
  <line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${height - margin.bottom}" stroke="#374151"/>
  <text x="18" y="${margin.top + plotH / 2}" transform="rotate(-90 18 ${margin.top + plotH / 2})" text-anchor="middle" font-size="13" fill="#374151">daily global active power</text>
  <text x="${margin.left + plotW / 2}" y="${height - 18}" text-anchor="middle" font-size="13" fill="#374151">forecast horizon</text>
  ${truthLine}
  ${predLines}
  ${legend}
</svg>
`;
}

function renderMetricsSvg(summaryRows) {
  const width = 1080;
  const height = 520;
  const margin = { left: 76, right: 36, top: 42, bottom: 90 };
  const rows = summaryRows.map((row) => ({ ...row, mse_mean: Number(row.mse_mean), mae_mean: Number(row.mae_mean) }));
  const maxMse = Math.max(...rows.map((row) => row.mse_mean)) * 1.12;
  const groups = [];
  for (const horizon of [...new Set(rows.map((row) => row.horizon))]) {
    for (const model of ['lstm', 'transformer', 'cnn_transformer']) {
      const row = rows.find((item) => Number(item.horizon) === Number(horizon) && item.model === model);
      if (row) groups.push(row);
    }
  }
  const barW = 64;
  const gap = 34;
  const plotH = height - margin.top - margin.bottom;
  const y = (value) => margin.top + (1 - value / maxMse) * plotH;
  const bars = groups
    .map((row, idx) => {
      const x = margin.left + idx * (barW + gap);
      const top = y(row.mse_mean);
      const h = height - margin.bottom - top;
      return `
        <rect x="${x}" y="${top}" width="${barW}" height="${h}" fill="${COLORS[row.model]}" rx="3"/>
        <text x="${x + barW / 2}" y="${top - 7}" text-anchor="middle" font-size="11" fill="#111827">${formatNumber(
        row.mse_mean,
        0
      )}</text>
        <text x="${x + barW / 2}" y="${height - margin.bottom + 20}" text-anchor="middle" font-size="11" fill="#374151">${MODEL_LABELS[
        row.model
      ]}</text>
        <text x="${x + barW / 2}" y="${height - margin.bottom + 38}" text-anchor="middle" font-size="11" fill="#6b7280">${row.horizon}d</text>`;
    })
    .join('\n');
  const ticks = axisTicks(0, maxMse);
  const grid = ticks
    .map((tick) => {
      const yy = y(tick);
      return `
        <line x1="${margin.left}" y1="${yy}" x2="${width - margin.right}" y2="${yy}" stroke="#e5e7eb"/>
        <text x="${margin.left - 10}" y="${yy + 4}" text-anchor="end" font-size="12" fill="#4b5563">${formatNumber(
        tick,
        0
      )}</text>`;
    })
    .join('\n');

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="${margin.left}" y="26" font-size="18" font-weight="700" fill="#111827">Mean MSE by Model and Forecast Length</text>
  ${grid}
  <line x1="${margin.left}" y1="${height - margin.bottom}" x2="${width - margin.right}" y2="${height -
    margin.bottom}" stroke="#374151"/>
  <line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${height - margin.bottom}" stroke="#374151"/>
  ${bars}
</svg>
`;
}

function main() {
  ensureDir(projectPath('results', 'figures'));
  const config = readJson(projectPath('config', 'project_config.json'));
  for (const horizon of config.horizons) {
    const files = ['lstm', 'transformer', 'cnn_transformer']
      .map((model) => projectPath('results', 'predictions', `${model}_h${horizon}_seed${config.seeds[0]}.json`))
      .filter((filePath) => fs.existsSync(filePath));
    if (files.length === 3) {
      const svg = renderComparisonSvg(horizon, files);
      fs.writeFileSync(projectPath('results', 'figures', `comparison_h${horizon}.svg`), svg, 'utf8');
    }
  }
  const summaryPath = projectPath('results', 'metrics_summary.csv');
  if (fs.existsSync(summaryPath)) {
    const summaryRows = readCsv(summaryPath);
    fs.writeFileSync(projectPath('results', 'figures', 'metrics_mse.svg'), renderMetricsSvg(summaryRows), 'utf8');
  }
  console.log('Wrote figures to results/figures');
}

main();
