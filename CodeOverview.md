# ConvNetJs2 的模組程式架構

* 原始碼 -- https://github.com/ccc-js/convnetjs2/tree/master/src

## net.js 主網路

主物件為 net.js 可以用來建立整個網路，例如:

```js
let layerDefs = []
layerDefs.push({ type: 'input', out_sx: 1, out_sy: 1, out_depth: 3 })
layerDefs.push({ type: 'fc', num_neurons: 5, activation: 'relu' })
layerDefs.push({ type: 'fc', num_neurons: 5, activation: 'relu' })
layerDefs.push({ type: 'regression', num_neurons: 1 })

let net = new convnetjs.Net()
net.makeLayers(layerDefs)
```

或者直接把儲存的網路重建出來，例如:

```js
  var net = new convnetjs.Net()
  net.fromJSON(json)
```

## Layers 層次模組

整合所有層次到一個模組中，方便引用：

```js
module.exports = {
  ConvLayer : require('./ConvLayer'),
  DropoutLayer : require('./DropoutLayer'),
  FullyConnLayer : require('./FullyConnLayer'),
  InputLayer : require('./InputLayer'),
  LocalResponseNormalizationLayer : require('./LocalResponseNormalizationLayer'),
  MaxoutLayer : require('./MaxoutLayer'),
  PoolLayer : require('./PoolLayer'),
  SigmoidLayer : require('./SigmoidLayer'),
  SoftmaxLayer : require('./SoftmaxLayer'),
  SVMLayer : require('./SVMLayer'),
  TanhLayer : require('./TanhLayer'),
  RegressionLayer : require('./RegressionLayer'),
  ReluLayer : require('./ReluLayer'),
  LocalResponseNormalizationLayer: require('./LocalResponseNormalizationLayer')
}

```

這些層次模組，會進行 forward 與 backward 傳遞，並根據答案正確或錯誤實施《反傳遞演算法》學習。

例如 SigmoidLayer 的原始碼如下。

```js
SigmoidLayer.prototype = {
  forward: function(V, is_training) {
    this.in_act = V;
    var V2 = V.cloneAndZero();
    var N = V.w.length;
    var V2w = V2.w;
    var Vw = V.w;
    for(var i=0;i<N;i++) { 
      V2w[i] = 1.0/(1.0+Math.exp(-Vw[i]));
    }
    this.out_act = V2;
    return this.out_act;
  },
  backward: function() {
    var V = this.in_act; // we need to set dw of this
    var V2 = this.out_act;
    var N = V.w.length;
    V.dw = Util.zeros(N); // zero out gradient wrt data
    for(var i=0;i<N;i++) {
      var v2wi = V2.w[i];
      V.dw[i] =  v2wi * (1.0 - v2wi) * V2.dw[i];
    }
  },
...
```

## Vol.js 多維向量 (目前最多到 3 維)

Vol 相當於 TensorFlow 中的 Tensor

```js
Vol.prototype = {
  get: function(x, y, d) { 
    var ix=((this.sx * y)+x)*this.depth+d;
    return this.w[ix];
  },
  set: function(x, y, d, v) { 
    var ix=((this.sx * y)+x)*this.depth+d;
    this.w[ix] = v; 
  },
...
```
