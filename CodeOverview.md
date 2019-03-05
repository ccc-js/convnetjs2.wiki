# ConvNetJs2 的程式架構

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

## 網頁介面

* 原始碼 -- https://github.com/ccc-js/convnetjs2demo/tree/master/demo

介面中的 js/images-demo.js 是 mnist 與 cifar10 共用的網路呈現模組，可以呈現出每一層網路的狀況。

* https://github.com/ccc-js/convnetjs2demo/blob/master/demo/js/images-demo.js

例如 mnist 裡就引用了該模組

* https://github.com/ccc-js/convnetjs2demo/blob/master/demo/mnist.html

```html
<script type="text/javascript">
  // ------------------------
  // BEGIN MNIST SPECIFIC STUFF
  // ------------------------
  classes_txt = ['0','1','2','3','4','5','6','7','8','9'];
  var dataset_name = "mnist";
  var num_batches = 21; // 20 training batches, 1 test
  var test_batch = 20;
  var num_samples_per_batch = 3000;
  var image_dimension = 28;
  var image_channels = 1;
  var use_validation_data = true;
  var random_flip = false;
  var random_position = false;

  var layer_defs, net, trainer;
  var t = "layer_defs = [];\n\
  layer_defs.push({type:'input', out_sx:24, out_sy:24, out_depth:1});\n\
  layer_defs.push({type:'conv', sx:5, filters:8, stride:1, pad:2, activation:'relu'});\n\
  layer_defs.push({type:'pool', sx:2, stride:2});\n\
  layer_defs.push({type:'conv', sx:5, filters:16, stride:1, pad:2, activation:'relu'});\n\
  layer_defs.push({type:'pool', sx:3, stride:3});\n\
  layer_defs.push({type:'softmax', num_classes:10});\n\
  \n\
  net = new convnetjs.Net();\n\
  net.makeLayers(layer_defs);\n\
  \n\
  trainer = new convnetjs.SGDTrainer(net, {method:'adadelta', batch_size:20, l2_decay:0.001});\n\
  ";
  // ------------------------
  // END MNIST SPECIFIC STUFF
  // ------------------------
</script>
<script src="js/images-demo.js"></script>
```

images-demo.js 的主程式如下:

```js
// int main
$(window).load(function() {

  $("#newnet").val(t);
  eval($("#newnet").val());

  update_net_param_display();

  for(var k=0;k<loaded.length;k++) { loaded[k] = false; }

  load_data_batch(0); // async load train set batch 0
  load_data_batch(test_batch); // async load test set
  start_fun();
});
```

其中 load_data_batch 會載入一張《包含大量影像樣本的影像》(通常是 1000張組合而成的)，例如:

* Batch_0 的影像 -- https://ccc-js.github.io/convnetjs2demo/demo/mnist/mnist_batch_0.png

```
var load_data_batch = function(batch_num) {
  // Load the dataset with JS in background
  data_img_elts[batch_num] = new Image();
  var data_img_elt = data_img_elts[batch_num];
  data_img_elt.onload = function() { 
    var data_canvas = document.createElement('canvas');
    data_canvas.width = data_img_elt.width;
    data_canvas.height = data_img_elt.height;
    var data_ctx = data_canvas.getContext("2d");
    data_ctx.drawImage(data_img_elt, 0, 0); // copy it over... bit wasteful :(
    img_data[batch_num] = data_ctx.getImageData(0, 0, data_canvas.width, data_canvas.height);
    loaded[batch_num] = true;
    if(batch_num < test_batch) { loaded_train_batches.push(batch_num); }
    console.log('finished loading data batch ' + batch_num);
  };
  data_img_elt.src = dataset_name + "/" + dataset_name + "_batch_" + batch_num + ".png";
}
```

接著 load_and_step 會被啟動

```
// loads a training image and trains on it with the network
var paused = false;
var load_and_step = function() {
  if(paused) return; 

  var sample = sample_training_instance();
  step(sample); // process this image
  
  //setTimeout(load_and_step, 0); // schedule the next iteration
}
```

接著會呼叫 step 啟動繪製程序

```js
var lossGraph = new cnnvis.Graph();
var xLossWindow = new cnnutil.Window(100);
var wLossWindow = new cnnutil.Window(100);
var trainAccWindow = new cnnutil.Window(100);
var valAccWindow = new cnnutil.Window(100);
var testAccWindow = new cnnutil.Window(50, 1);
var step_num = 0;
var step = function(sample) {

  var x = sample.x;
  var y = sample.label;

  if(sample.isval) {
    // use x to build our estimate of validation error
    net.forward(x);
    var yhat = net.getPrediction();
    var val_acc = yhat === y ? 1.0 : 0.0;
    valAccWindow.add(val_acc);
    return; // get out
  }

  // train on it with network
  var stats = trainer.train(x, y);
  var lossx = stats.cost_loss;
  var lossw = stats.l2_decay_loss;

  // keep track of stats such as the average training error and loss
  var yhat = net.getPrediction();
  var train_acc = yhat === y ? 1.0 : 0.0;
  xLossWindow.add(lossx);
  wLossWindow.add(lossw);
  trainAccWindow.add(train_acc);

  // visualize training status
  var train_elt = document.getElementById("trainstats");
  train_elt.innerHTML = '';
  var t = 'Forward time per example: ' + stats.fwd_time + 'ms';
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));
  var t = 'Backprop time per example: ' + stats.bwd_time + 'ms';
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));
  var t = 'Classification loss: ' + f2t(xLossWindow.get_average());
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));
  var t = 'L2 Weight decay loss: ' + f2t(wLossWindow.get_average());
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));
  var t = 'Training accuracy: ' + f2t(trainAccWindow.get_average());
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));
  var t = 'Validation accuracy: ' + f2t(valAccWindow.get_average());
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));
  var t = 'Examples seen: ' + step_num;
  train_elt.appendChild(document.createTextNode(t));
  train_elt.appendChild(document.createElement('br'));

  // visualize activations
  if(step_num % 100 === 0) {
    var vis_elt = document.getElementById("visnet");
    visualize_activations(net, vis_elt);
  }

  // log progress to graph, (full loss)
  if(step_num % 200 === 0) {
    var xa = xLossWindow.get_average();
    var xw = wLossWindow.get_average();
    if(xa >= 0 && xw >= 0) { // if they are -1 it means not enough data was accumulated yet for estimates
      lossGraph.add(step_num, xa + xw);
      lossGraph.drawSelf(document.getElementById("lossgraph"));
    }
  }

  // run prediction on test set
  if((step_num % 100 === 0 && step_num > 0) || step_num===100) {
    test_predict();
  }
  step_num++;
}
```

而 step 函數則會呼叫 visualize_activations 去繪製網路圖形與訓練呈現結果。

```js
var visualize_activations = function(net, elt) {

  // clear the element
  elt.innerHTML = "";

  // show activations in each layer
  var N = net.layers.length;
  for(var i=0;i<N;i++) {
    var L = net.layers[i];

    var layer_div = document.createElement('div');

    // visualize activations
    var activations_div = document.createElement('div');
    activations_div.appendChild(document.createTextNode('Activations:'));
    activations_div.appendChild(document.createElement('br'));
    activations_div.className = 'layer_act';
    var scale = 2;
    if(L.layer_type==='softmax' || L.layer_type==='fc') scale = 10; // for softmax
    
    // HACK to draw in color in input layer
    if(i===0) {
      draw_activations_COLOR(activations_div, L.out_act, scale);
      draw_activations_COLOR(activations_div, L.out_act, scale, true);
...
```

