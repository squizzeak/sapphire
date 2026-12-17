// Drive the actual worklet with Web Audio's reusable 128-sample input blocks.
import assert from 'node:assert/strict';

let Processor;
globalThis.AudioWorkletProcessor = class {};
globalThis.registerProcessor = (name, ctor) => {
    assert.equal(name, 'conv-capture');
    Processor = ctor;
};
await import('../../interfaces/web/static/features/conv-capture-worklet.js');

for (const [levels, expected] of [
    [[0.5], 0.5], [[0, 0.5], 0.25], [[-0.5, 0], -0.25],
    [[1, 1], 1], [[0, 0], 0],
]) {
    const capture = new Processor();
    const batches = [];
    capture.port = { postMessage: data => batches.push(data) };
    const input = levels.map(() => new Float32Array(128));
    assert.equal(capture.process([[]]), true);
    for (let block = 0; block < 16; block++) {
        input.forEach((ch, i) => ch.fill(levels[i]));
        assert.equal(capture.process([input]), true);
        input.forEach(ch => ch.fill(0));
    }
    assert.equal(batches.length, 1);
    assert.equal(batches[0].length, 2048);
    assert.ok(batches[0].every(sample => sample === expected));
}
