const { projectPath, readCsv, readJson } = require('./utils');

function toNumberRow(row, columns) {
  const out = { date: row.date };
  for (const col of columns) {
    const value = Number(row[col]);
    out[col] = Number.isFinite(value) ? value : 0;
  }
  return out;
}

function computeScalerFromSamples(rows, samples, featureColumns, targetColumn) {
  const featureSums = Array(featureColumns.length).fill(0);
  const featureSqSums = Array(featureColumns.length).fill(0);
  let featureCount = 0;
  let targetSum = 0;
  let targetSqSum = 0;
  let targetCount = 0;

  for (const sample of samples) {
    for (let idx = sample.input_start_idx; idx <= sample.input_end_idx; idx += 1) {
      featureColumns.forEach((col, colIdx) => {
        const value = rows[idx][col];
        featureSums[colIdx] += value;
        featureSqSums[colIdx] += value * value;
      });
      featureCount += 1;
    }
    for (let idx = sample.target_start_idx; idx <= sample.target_end_idx; idx += 1) {
      const value = rows[idx][targetColumn];
      targetSum += value;
      targetSqSum += value * value;
      targetCount += 1;
    }
  }

  const featureMean = featureSums.map((sum) => sum / featureCount);
  const featureStd = featureSqSums.map((sumSq, idx) => {
    const variance = Math.max(sumSq / featureCount - featureMean[idx] ** 2, 1e-8);
    return Math.sqrt(variance);
  });
  const targetMean = targetSum / targetCount;
  const targetStd = Math.sqrt(Math.max(targetSqSum / targetCount - targetMean ** 2, 1e-8));

  return { featureMean, featureStd, targetMean, targetStd };
}

function makeArrays(rows, samples, featureColumns, targetColumn, scaler) {
  const x = [];
  const y = [];
  const yRaw = [];
  const targetDates = [];

  for (const sample of samples) {
    const xSample = [];
    for (let idx = sample.input_start_idx; idx <= sample.input_end_idx; idx += 1) {
      xSample.push(
        featureColumns.map((col, colIdx) => {
          return (rows[idx][col] - scaler.featureMean[colIdx]) / scaler.featureStd[colIdx];
        })
      );
    }
    const ySample = [];
    const yRawSample = [];
    const dateSample = [];
    for (let idx = sample.target_start_idx; idx <= sample.target_end_idx; idx += 1) {
      const value = rows[idx][targetColumn];
      yRawSample.push(value);
      ySample.push((value - scaler.targetMean) / scaler.targetStd);
      dateSample.push(rows[idx].date);
    }
    x.push(xSample);
    y.push(ySample);
    yRaw.push(yRawSample);
    targetDates.push(dateSample);
  }

  return { x, y, yRaw, targetDates, samples };
}

function parseSampleRows(rows) {
  return rows.map((row) => ({
    sample_id: Number(row.sample_id),
    split: row.split,
    input_start_idx: Number(row.input_start_idx),
    input_end_idx: Number(row.input_end_idx),
    target_start_idx: Number(row.target_start_idx),
    target_end_idx: Number(row.target_end_idx),
    input_start_date: row.input_start_date,
    input_end_date: row.input_end_date,
    target_start_date: row.target_start_date,
    target_end_date: row.target_end_date
  }));
}

function loadDataset(horizon) {
  const config = readJson(projectPath('config', 'project_config.json'));
  const dailyRows = readCsv(projectPath('data', 'processed', 'daily_power_weather.csv')).map((row) =>
    toNumberRow(row, config.featureColumns)
  );
  const sampleRows = parseSampleRows(readCsv(projectPath('data', 'samples', `samples_h${horizon}.csv`)));
  const trainAll = sampleRows.filter((sample) => sample.split === 'train');
  const testSamples = sampleRows.filter((sample) => sample.split === 'test');
  const valCount = Math.max(1, Math.floor(trainAll.length * config.validationRatio));
  const trainSamples = trainAll.slice(0, trainAll.length - valCount);
  const valSamples = trainAll.slice(trainAll.length - valCount);
  const scaler = computeScalerFromSamples(dailyRows, trainSamples, config.featureColumns, config.targetColumn);

  return {
    config,
    horizon,
    featureCount: config.featureColumns.length,
    scaler,
    train: makeArrays(dailyRows, trainSamples, config.featureColumns, config.targetColumn, scaler),
    val: makeArrays(dailyRows, valSamples, config.featureColumns, config.targetColumn, scaler),
    test: makeArrays(dailyRows, testSamples, config.featureColumns, config.targetColumn, scaler),
    dailyRows
  };
}

function inverseTarget(values, scaler) {
  if (Array.isArray(values[0])) {
    return values.map((row) => row.map((value) => value * scaler.targetStd + scaler.targetMean));
  }
  return values.map((value) => value * scaler.targetStd + scaler.targetMean);
}

module.exports = {
  loadDataset,
  inverseTarget
};
