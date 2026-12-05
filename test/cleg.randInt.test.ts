// randInt(a, b) (shared/clegEval.ts): draws integers from a..b inclusive and rejects non-integer or
// reversed bounds.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { runCleg } from '../shared/clegEval.ts';

const draw = (source: string, seed: number) => (runCleg(source, seed) as { value: number }).value;

test('randInt(a, b) stays within a..b and reaches both ends', () => {
    const seen = new Set<number>();
    for (let seed = 0; seed < 200; seed++) {
        const v = draw('randInt(7, 13);', seed);
        assert.ok(Number.isInteger(v) && v >= 7 && v <= 13, `seed ${seed}: ${v}`);
        seen.add(v);
    }
    assert.deepEqual([...seen].sort((x, y) => x - y), [7, 8, 9, 10, 11, 12, 13]);
    assert.equal(draw('randInt(-2, -2);', 0), -2);
});

test('randInt rejects non-integer arguments and a > b', () => {
    assert.throws(() => runCleg('randInt(1.5, 3);', 0), /argument 1 must be an integer/);
    assert.throws(() => runCleg('randInt(1, 3.5);', 0), /argument 2 must be an integer/);
    assert.throws(() => runCleg('randInt(4, 3);', 0), /requires a <= b/);
});
