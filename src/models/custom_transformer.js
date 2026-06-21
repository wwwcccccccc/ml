const tf = require('@tensorflow/tfjs');

function positionalEncoding(length, depth) {
  const values = [];
  for (let pos = 0; pos < length; pos += 1) {
    const row = [];
    for (let i = 0; i < depth; i += 1) {
      const denominator = Math.pow(10000, (2 * Math.floor(i / 2)) / depth);
      const angle = pos / denominator;
      row.push(i % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
    }
    values.push(row);
  }
  return tf.tensor3d([values], [1, length, depth]);
}

function variable(initializer, shape, name) {
  return tf.variable(initializer.apply(shape), true, name);
}

function layerNorm(x, gamma, beta) {
  const mean = x.mean(-1, true);
  const variance = x.sub(mean).square().mean(-1, true);
  return x.sub(mean).div(variance.add(1e-5).sqrt()).mul(gamma).add(beta);
}

function makeInitializer(seed) {
  return tf.initializers.glorotUniform({ seed });
}

function createTransformerModel(options) {
  const {
    inputWindow,
    featureCount,
    horizon,
    dModel,
    dFF,
    convKernel = 5,
    seed = 1,
    useConv = false
  } = options;
  const init = makeInitializer(seed);
  const zero = tf.initializers.zeros();
  const one = tf.initializers.ones();
  const vars = [];
  const addVar = (tensorVar) => {
    vars.push(tensorVar);
    return tensorVar;
  };

  const model = {
    useConv,
    positional: positionalEncoding(inputWindow, dModel),
    variables: vars
  };

  if (useConv) {
    model.convKernel = addVar(variable(init, [convKernel, featureCount, dModel], 'conv_kernel'));
    model.convBias = addVar(variable(zero, [dModel], 'conv_bias'));
  } else {
    model.wInput = addVar(variable(init, [featureCount, dModel], 'w_input'));
    model.bInput = addVar(variable(zero, [dModel], 'b_input'));
  }

  model.wQ = addVar(variable(init, [dModel, dModel], 'w_q'));
  model.wK = addVar(variable(init, [dModel, dModel], 'w_k'));
  model.wV = addVar(variable(init, [dModel, dModel], 'w_v'));
  model.wO = addVar(variable(init, [dModel, dModel], 'w_o'));
  model.gamma1 = addVar(variable(one, [dModel], 'gamma1'));
  model.beta1 = addVar(variable(zero, [dModel], 'beta1'));
  model.gamma2 = addVar(variable(one, [dModel], 'gamma2'));
  model.beta2 = addVar(variable(zero, [dModel], 'beta2'));
  model.wFF1 = addVar(variable(init, [dModel, dFF], 'w_ff1'));
  model.bFF1 = addVar(variable(zero, [dFF], 'b_ff1'));
  model.wFF2 = addVar(variable(init, [dFF, dModel], 'w_ff2'));
  model.bFF2 = addVar(variable(zero, [dModel], 'b_ff2'));
  model.wOut = addVar(variable(init, [inputWindow * dModel, horizon], 'w_out'));
  model.bOut = addVar(variable(zero, [horizon], 'b_out'));

  model.forward = function forward(x) {
    return tf.tidy(() => {
      const batch = x.shape[0];
      let h;
      if (this.useConv) {
        h = tf.relu(tf.conv1d(x, this.convKernel, 1, 'same').add(this.convBias));
      } else {
        h = x
          .reshape([batch * inputWindow, featureCount])
          .matMul(this.wInput)
          .add(this.bInput)
          .reshape([batch, inputWindow, dModel]);
      }
      h = h.add(this.positional);

      const flat = h.reshape([batch * inputWindow, dModel]);
      const q = flat.matMul(this.wQ).reshape([batch, inputWindow, dModel]);
      const k = flat.matMul(this.wK).reshape([batch, inputWindow, dModel]);
      const v = flat.matMul(this.wV).reshape([batch, inputWindow, dModel]);
      const scores = q.matMul(k, false, true).div(Math.sqrt(dModel));
      const attention = tf.softmax(scores, -1);
      const context = attention
        .matMul(v)
        .reshape([batch * inputWindow, dModel])
        .matMul(this.wO)
        .reshape([batch, inputWindow, dModel]);

      const h1 = layerNorm(h.add(context), this.gamma1, this.beta1);
      const ff = h1
        .reshape([batch * inputWindow, dModel])
        .matMul(this.wFF1)
        .add(this.bFF1)
        .relu()
        .matMul(this.wFF2)
        .add(this.bFF2)
        .reshape([batch, inputWindow, dModel]);
      const h2 = layerNorm(h1.add(ff), this.gamma2, this.beta2);
      return h2.reshape([batch, inputWindow * dModel]).matMul(this.wOut).add(this.bOut);
    });
  };

  model.dispose = function dispose() {
    this.positional.dispose();
    this.variables.forEach((v) => v.dispose());
  };

  return model;
}

module.exports = {
  createTransformerModel
};
