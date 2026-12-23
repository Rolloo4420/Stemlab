/* A helper thread of the LSTM kernel: sleeps until the separation worker has a layer, then takes tasks from it. */
'use strict';
onmessage = async (e) => {
  const { module, memory, control, sp, scratch, job } = e.data;
  const wasm = (await WebAssembly.instantiate(module, { env: { memory } })).exports;
  wasm.__stack_pointer.value = sp;
  postMessage('ready');
  for (let seen = 0; ;) {
    Atomics.wait(control, 0, seen);
    seen = Atomics.load(control, 0);
    wasm.lstm_work(job, scratch);
    Atomics.add(control, 1, 1);
    Atomics.notify(control, 1);
  }
};
