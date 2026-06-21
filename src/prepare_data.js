const fs = require('fs');
const readline = require('readline');
const {
  ensureDir,
  projectPath,
  readCsv,
  readJson,
  writeCsv,
  writeJson
} = require('./lib/utils');

const config = readJson(projectPath('config', 'project_config.json'));

const POWER_PATH = projectPath(
  'data',
  'raw',
  'power',
  'individual_household_electric_power_consumption',
  'household_power_consumption.txt'
);
const DAILY_PATH = projectPath('data', 'processed', 'daily_power_weather.csv');
const DAILY_TRAIN_PATH = projectPath('data', 'processed', 'train.csv');
const DAILY_TEST_PATH = projectPath('data', 'processed', 'test.csv');

function parsePowerDate(dateText) {
  const [day, month, year] = dateText.split('/').map(Number);
  return new Date(Date.UTC(year, month - 1, day));
}

function dateKey(date) {
  return date.toISOString().slice(0, 10);
}

function monthKeyFromDate(date) {
  const year = date.getUTCFullYear();
  const month = String(date.getUTCMonth() + 1).padStart(2, '0');
  return `${year}${month}`;
}

function safeNumber(value) {
  if (value === '?' || value === '' || value === undefined) return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function getDayBucket(map, key) {
  if (!map.has(key)) {
    map.set(key, {
      date: key,
      count: 0,
      missing_rows: 0,
      global_active_power: 0,
      global_reactive_power: 0,
      voltage_sum: 0,
      voltage_count: 0,
      global_intensity_sum: 0,
      global_intensity_count: 0,
      sub_metering_1: 0,
      sub_metering_2: 0,
      sub_metering_3: 0
    });
  }
  return map.get(key);
}

async function aggregatePowerByDay() {
  const daily = new Map();
  const stream = fs.createReadStream(POWER_PATH, { encoding: 'utf8' });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });
  let header = null;
  let totalRows = 0;
  let usableRows = 0;

  for await (const line of rl) {
    if (!line.trim()) continue;
    if (!header) {
      header = line.split(';');
      continue;
    }
    totalRows += 1;
    const values = line.split(';');
    const row = Object.fromEntries(header.map((col, idx) => [col, values[idx]]));
    const date = parsePowerDate(row.Date);
    const key = dateKey(date);
    const bucket = getDayBucket(daily, key);
    bucket.count += 1;

    const gap = safeNumber(row.Global_active_power);
    const grp = safeNumber(row.Global_reactive_power);
    const voltage = safeNumber(row.Voltage);
    const intensity = safeNumber(row.Global_intensity);
    const sm1 = safeNumber(row.Sub_metering_1);
    const sm2 = safeNumber(row.Sub_metering_2);
    const sm3 = safeNumber(row.Sub_metering_3);

    if ([gap, grp, voltage, intensity, sm1, sm2, sm3].some((value) => value === null)) {
      bucket.missing_rows += 1;
      continue;
    }

    usableRows += 1;
    bucket.global_active_power += gap;
    bucket.global_reactive_power += grp;
    bucket.voltage_sum += voltage;
    bucket.voltage_count += 1;
    bucket.global_intensity_sum += intensity;
    bucket.global_intensity_count += 1;
    bucket.sub_metering_1 += sm1;
    bucket.sub_metering_2 += sm2;
    bucket.sub_metering_3 += sm3;
  }

  return {
    rows: Array.from(daily.values()).sort((a, b) => a.date.localeCompare(b.date)),
    totalRows,
    usableRows
  };
}

function loadWeatherRows() {
  const rows = readCsv(projectPath(config.weatherStation.sourceFile), ';');
  const selected = rows.filter((row) => row.NUM_POSTE === config.weatherStation.numPoste);
  const weatherByMonth = new Map();
  for (const row of selected) {
    const rrRaw = safeNumber(row.RR);
    weatherByMonth.set(row.AAAAMM, {
      RR: rrRaw === null ? null : rrRaw / 10,
      NBJRR1: safeNumber(row.NBJRR1),
      NBJRR5: safeNumber(row.NBJRR5),
      NBJRR10: safeNumber(row.NBJRR10),
      NBJBROU: safeNumber(row.NBJBROU)
    });
  }
  return weatherByMonth;
}

function fillMissingNumeric(rows, columns) {
  for (const col of columns) {
    let previous = null;
    for (const row of rows) {
      if (row[col] === null || row[col] === undefined || Number.isNaN(row[col])) {
        row[col] = previous;
      } else {
        previous = row[col];
      }
    }
    let next = null;
    for (let i = rows.length - 1; i >= 0; i -= 1) {
      if (rows[i][col] === null || rows[i][col] === undefined || Number.isNaN(rows[i][col])) {
        rows[i][col] = next ?? 0;
      } else {
        next = rows[i][col];
      }
    }
  }
}

function buildDailyRows(powerRows, weatherByMonth) {
  const rows = powerRows.map((bucket) => {
    const date = new Date(`${bucket.date}T00:00:00Z`);
    const month = date.getUTCMonth() + 1;
    const dow = date.getUTCDay();
    const startOfYear = new Date(Date.UTC(date.getUTCFullYear(), 0, 1));
    const doy = Math.floor((date - startOfYear) / 86400000) + 1;
    const monthWeather = weatherByMonth.get(monthKeyFromDate(date)) ?? {};
    const voltage = bucket.voltage_count > 0 ? bucket.voltage_sum / bucket.voltage_count : null;
    const intensity =
      bucket.global_intensity_count > 0 ? bucket.global_intensity_sum / bucket.global_intensity_count : null;
    const remainder =
      bucket.global_active_power * 1000 / 60 -
      (bucket.sub_metering_1 + bucket.sub_metering_2 + bucket.sub_metering_3);

    return {
      date: bucket.date,
      global_active_power: bucket.global_active_power,
      global_reactive_power: bucket.global_reactive_power,
      voltage,
      global_intensity: intensity,
      sub_metering_1: bucket.sub_metering_1,
      sub_metering_2: bucket.sub_metering_2,
      sub_metering_3: bucket.sub_metering_3,
      sub_metering_remainder: remainder,
      RR: monthWeather.RR ?? null,
      NBJRR1: monthWeather.NBJRR1 ?? null,
      NBJRR5: monthWeather.NBJRR5 ?? null,
      NBJRR10: monthWeather.NBJRR10 ?? null,
      NBJBROU: monthWeather.NBJBROU ?? null,
      month_sin: Math.sin((2 * Math.PI * month) / 12),
      month_cos: Math.cos((2 * Math.PI * month) / 12),
      dow_sin: Math.sin((2 * Math.PI * dow) / 7),
      dow_cos: Math.cos((2 * Math.PI * dow) / 7),
      doy_sin: Math.sin((2 * Math.PI * doy) / 366),
      doy_cos: Math.cos((2 * Math.PI * doy) / 366),
      is_weekend: dow === 0 || dow === 6 ? 1 : 0,
      raw_minute_rows: bucket.count,
      missing_minute_rows: bucket.missing_rows
    };
  });

  fillMissingNumeric(rows, [
    'global_active_power',
    'global_reactive_power',
    'voltage',
    'global_intensity',
    'sub_metering_1',
    'sub_metering_2',
    'sub_metering_3',
    'sub_metering_remainder',
    'RR',
    'NBJRR1',
    'NBJRR5',
    'NBJRR10',
    'NBJBROU'
  ]);

  return rows;
}

function writeSampleManifests(rows) {
  for (const horizon of config.horizons) {
    const total = rows.length - config.inputWindow - horizon + 1;
    if (total <= 0) {
      throw new Error(`Not enough daily rows for horizon ${horizon}.`);
    }
    const samples = [];
    for (let start = 0; start < total; start += 1) {
      const inputStart = start;
      const inputEnd = start + config.inputWindow - 1;
      const targetStart = start + config.inputWindow;
      const targetEnd = start + config.inputWindow + horizon - 1;
      samples.push({
        sample_id: start,
        split: 'train',
        input_start_idx: inputStart,
        input_end_idx: inputEnd,
        target_start_idx: targetStart,
        target_end_idx: targetEnd,
        input_start_date: rows[inputStart].date,
        input_end_date: rows[inputEnd].date,
        target_start_date: rows[targetStart].date,
        target_end_date: rows[targetEnd].date
      });
    }
    const splitIndex = Math.floor(samples.length * (1 - config.testRatio));
    samples.forEach((sample, idx) => {
      sample.split = idx < splitIndex ? 'train' : 'test';
    });
    writeCsv(projectPath('data', 'samples', `samples_h${horizon}.csv`), samples, Object.keys(samples[0]));
  }
}

async function main() {
  ensureDir(projectPath('data', 'processed'));
  ensureDir(projectPath('data', 'samples'));

  console.log('Aggregating minute-level power data to daily rows...');
  const power = await aggregatePowerByDay();
  console.log(`Read ${power.totalRows} minute rows, usable rows: ${power.usableRows}.`);

  console.log(`Loading weather station ${config.weatherStation.numPoste} (${config.weatherStation.name})...`);
  const weather = loadWeatherRows();
  const dailyRows = buildDailyRows(power.rows, weather);

  const columns = [
    'date',
    ...config.featureColumns,
    'raw_minute_rows',
    'missing_minute_rows'
  ];
  writeCsv(DAILY_PATH, dailyRows, columns);

  const daySplitIndex = Math.floor(dailyRows.length * (1 - config.testRatio));
  writeCsv(DAILY_TRAIN_PATH, dailyRows.slice(0, daySplitIndex), columns);
  writeCsv(DAILY_TEST_PATH, dailyRows.slice(daySplitIndex), columns);
  writeSampleManifests(dailyRows);

  writeJson(projectPath('data', 'processed', 'preprocess_summary.json'), {
    dailyRows: dailyRows.length,
    dateStart: dailyRows[0].date,
    dateEnd: dailyRows[dailyRows.length - 1].date,
    totalMinuteRows: power.totalRows,
    usableMinuteRows: power.usableRows,
    droppedMinuteRows: power.totalRows - power.usableRows,
    weatherStation: config.weatherStation,
    featureColumns: config.featureColumns,
    targetColumn: config.targetColumn,
    sampleFiles: config.horizons.map((horizon) => `data/samples/samples_h${horizon}.csv`)
  });

  console.log(`Wrote ${DAILY_PATH}`);
  console.log(`Wrote ${DAILY_TRAIN_PATH} and ${DAILY_TEST_PATH}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
