const tf = require('@tensorflow/tfjs');
const { loadDataset, inverseTarget } = require('./lib/dataset');
const {
  ensureDir,
  projectPath,
  readJson,
  writeCsv,
  writeJson,
  shuffleInPlace,
  mse,
  mae,
  mean,
  std
} = require('./lib/utils');
const { createTransformerModel } = require('./models/custom_transformer');

function flatten(rows) {
  return rows.flat();
}

function buildLstmModel({ inputWindow, featureCount, horizon, units, seed, learningRate }) {
  const model = tf.sequential();
  model.add(
    tf.layers.lstm({
      units,
      inputShape: [inputWindow, featureCount],
      kernelInitializer: tf.initializers.glorotUniform({ seed }),
      recurrentInitializer: tf.initializers.glorotUniform({ seed: seed + 1 })
    })
  );
  model.add(tf.layers.dense({ units: horizon, kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 2 }) }));
  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: 'meanSquaredError',
    metrics: ['mae']
  });
  return model;
}

function evaluateRaw(yRaw, predRaw) {
  return {
    mse: mse(flatten(yRaw), flatten(predRaw)),
    mae: mae(flatten(yRaw), flatten(predRaw))
  };
}

function tensorData(dataset) {
  return {
    xTrain: tf.tensor3d(dataset.train.x),
    yTrain: tf.tensor2d(dataset.train.y),
    xVal: tf.tensor3d(dataset.val.x),
    yVal: tf.tensor2d(dataset.val.y),
    xTest: tf.tensor3d(dataset.test.x),
    yTest: tf.tensor2d(dataset.test.y)
  };
}

function disposeTensors(tensors) {
  Object.values(tensors).forEach((tensor) => tensor.dispose());
}

function predictInBatches(predictFn, xTensor, batchSize = 64) {
  const rows = [];
  const n = xTensor.shape[0];
  for (let start = 0; start < n; start += batchSize) {
    const end = Math.min(n, start + batchSize);
    const idx = tf.tensor1d(
      Array.from({ length: end - start }, (_, offset) => start + offset),
      'int32'
    );
    const batch = tf.gather(xTensor, idx);
    const pred = predictFn(batch);
    rows.push(...pred.arraySync());
    idx.dispose();
    batch.dispose();
    pred.dispose();
  }
  return rows;
}

async function trainLstm(dataset, seed) {
  const config = dataset.config;
  const tensors = tensorData(dataset);
  const model = buildLstmModel({
    inputWindow: config.inputWindow,
    featureCount: dataset.featureCount,
    horizon: dataset.horizon,
    units: config.modelSize.lstmUnits,
    seed,
    learningRate: config.learningRate.lstm
  });

  const history = await model.fit(tensors.xTrain, tensors.yTrain, {
    epochs: config.epochs.lstm,
    batchSize: config.batchSize,
    shuffle: true,
    validationData: [tensors.xVal, tensors.yVal],
    verbose: 0
  });

  const predNorm = predictInBatches((x) => model.predict(x), tensors.xTest, 64);
  const predRaw = inverseTarget(predNorm, dataset.scaler);
  const metrics = evaluateRaw(dataset.test.yRaw, predRaw);
  const lastEpoch = history.history.loss.length - 1;

  model.dispose();
  disposeTensors(tensors);

  return {
    metrics,
    predRaw,
    history: {
      trainLoss: history.history.loss[lastEpoch],
      valLoss: history.history.val_loss[lastEpoch]
    }
  };
}

function evaluateNormalized(model, xTensor, yTensor) {
  const pred = model.forward(xTensor);
  const lossTensor = pred.sub(yTensor).square().mean();
  const value = lossTensor.dataSync()[0];
  pred.dispose();
  lossTensor.dispose();
  return value;
}

async function trainCustomTransformer(dataset, seed, kind) {
  const config = dataset.config;
  const tensors = tensorData(dataset);
  const useConv = kind === 'cnn_transformer';
  const model = createTransformerModel({
    inputWindow: config.inputWindow,
    featureCount: dataset.featureCount,
    horizon: dataset.horizon,
    dModel: config.modelSize.dModel,
    dFF: config.modelSize.dFF,
    convKernel: config.modelSize.convKernel,
    seed,
    useConv
  });
  const optimizer = tf.train.adam(config.learningRate[kind]);
  const trainSize = tensors.xTrain.shape[0];
  const history = [];

  for (let epoch = 0; epoch < config.epochs[kind]; epoch += 1) {
    const order = Array.from({ length: trainSize }, (_, idx) => idx);
    shuffleInPlace(order, seed * 1000 + epoch);
    for (let start = 0; start < trainSize; start += config.batchSize) {
      const batchIds = order.slice(start, Math.min(trainSize, start + config.batchSize));
      const idx = tf.tensor1d(batchIds, 'int32');
      const loss = optimizer.minimize(() => {
        const xb = tf.gather(tensors.xTrain, idx);
        const yb = tf.gather(tensors.yTrain, idx);
        const pred = model.forward(xb);
        return pred.sub(yb).square().mean();
      }, true, model.variables);
      idx.dispose();
      if (loss) loss.dispose();
    }
    const trainLoss = evaluateNormalized(model, tensors.xTrain, tensors.yTrain);
    const valLoss = evaluateNormalized(model, tensors.xVal, tensors.yVal);
    history.push({ epoch: epoch + 1, trainLoss, valLoss });
    await tf.nextFrame();
  }

  const predNorm = predictInBatches((x) => model.forward(x), tensors.xTest, 64);
  const predRaw = inverseTarget(predNorm, dataset.scaler);
  const metrics = evaluateRaw(dataset.test.yRaw, predRaw);
  const last = history[history.length - 1];

  model.dispose();
  disposeTensors(tensors);

  return {
    metrics,
    predRaw,
    history: {
      trainLoss: last.trainLoss,
      valLoss: last.valLoss
    }
  };
}

function saveRepresentativePrediction(dataset, modelName, seed, predRaw) {
  const config = dataset.config;
  if (seed !== config.seeds[0]) return;
  const sampleIndex = Math.floor(dataset.test.samples.length * 0.65);
  const filePath = projectPath(
    'results',
    'predictions',
    `${modelName}_h${dataset.horizon}_seed${seed}.json`
  );
  writeJson(filePath, {
    model: modelName,
    horizon: dataset.horizon,
    seed,
    sample: dataset.test.samples[sampleIndex],
    dates: dataset.test.targetDates[sampleIndex],
    groundTruth: dataset.test.yRaw[sampleIndex],
    prediction: predRaw[sampleIndex]
  });
}

function aggregateMetrics(rows) {
  const groups = new Map();
  for (const row of rows) {
    const key = `${row.model}|${row.horizon}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  return Array.from(groups.entries()).map(([key, groupRows]) => {
    const [model, horizon] = key.split('|');
    const mses = groupRows.map((row) => row.mse);
    const maes = groupRows.map((row) => row.mae);
    return {
      model,
      horizon: Number(horizon),
      runs: groupRows.length,
      mse_mean: mean(mses),
      mse_std: std(mses),
      mae_mean: mean(maes),
      mae_std: std(maes)
    };
  });
}

async function runOne(dataset, modelName, seed) {
  const start = Date.now();
  let result;
  if (modelName === 'lstm') {
    result = await trainLstm(dataset, seed);
  } else {
    result = await trainCustomTransformer(dataset, seed, modelName);
  }
  const seconds = (Date.now() - start) / 1000;
  saveRepresentativePrediction(dataset, modelName, seed, result.predRaw);
  return {
    model: modelName,
    horizon: dataset.horizon,
    seed,
    mse: result.metrics.mse,
    mae: result.metrics.mae,
    train_loss_final: result.history.trainLoss,
    val_loss_final: result.history.valLoss,
    seconds
  };
}

async function main() {
  ensureDir(projectPath('results'));
  ensureDir(projectPath('results', 'predictions'));
  const config = readJson(projectPath('config', 'project_config.json'));
  if (process.env.SMOKE_TEST === '1') {
    config.epochs.lstm = 1;
    config.epochs.transformer = 1;
    config.epochs.cnn_transformer = 1;
    config.seeds = [config.seeds[0]];
  }
  const modelNames = (process.env.ONLY_MODEL
    ? process.env.ONLY_MODEL.split(',').map((name) => name.trim())
    : ['lstm', 'transformer', 'cnn_transformer']
  ).filter(Boolean);
  const horizons = process.env.ONLY_HORIZON
    ? process.env.ONLY_HORIZON.split(',').map((value) => Number(value.trim()))
    : config.horizons;
  const seeds = process.env.ONLY_SEED
    ? process.env.ONLY_SEED.split(',').map((value) => Number(value.trim()))
    : config.seeds;
  const metricRows = [];

  console.log(`Using TensorFlow.js ${tf.version.tfjs} backend: ${tf.getBackend()}`);
  for (const horizon of horizons) {
    const dataset = loadDataset(horizon);
    if (process.env.SMOKE_TEST === '1') {
      dataset.config.epochs.lstm = 1;
      dataset.config.epochs.transformer = 1;
      dataset.config.epochs.cnn_transformer = 1;
    }
    console.log(
      `Dataset h=${horizon}: train=${dataset.train.x.length}, val=${dataset.val.x.length}, test=${dataset.test.x.length}, features=${dataset.featureCount}`
    );
    for (const modelName of modelNames) {
      for (const seed of seeds) {
        console.log(`Training ${modelName} horizon=${horizon} seed=${seed}...`);
        const row = await runOne(dataset, modelName, seed);
        metricRows.push(row);
        console.log(
          `Done ${modelName} h=${horizon} seed=${seed}: MSE=${row.mse.toFixed(3)}, MAE=${row.mae.toFixed(
            3
          )}, ${row.seconds.toFixed(1)}s`
        );
      }
    }
  }

  const metricColumns = [
    'model',
    'horizon',
    'seed',
    'mse',
    'mae',
    'train_loss_final',
    'val_loss_final',
    'seconds'
  ];
  writeCsv(projectPath('results', 'metrics_runs.csv'), metricRows, metricColumns);
  const summaryRows = aggregateMetrics(metricRows);
  writeCsv(projectPath('results', 'metrics_summary.csv'), summaryRows, [
    'model',
    'horizon',
    'runs',
    'mse_mean',
    'mse_std',
    'mae_mean',
    'mae_std'
  ]);
  writeJson(projectPath('results', 'metrics_summary.json'), summaryRows);
  console.log('Wrote results/metrics_runs.csv and results/metrics_summary.csv');
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
