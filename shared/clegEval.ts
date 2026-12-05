/**
 * cleg's builtin-function table (BUILTIN_FUNCTIONS) and its tree-walking evaluator, plus the
 * runCleg/buildBoardFromCleg-style entry points every consumer outside cleg's own files actually
 * uses - see shared/clegBase.ts's own top comment for the cleg language itself (grammar, semantics,
 * the four-file split this is one part of).
 *
 * A BuiltinFunction (see its own doc comment below) bundles a `checkCall` (static type-checking)
 * alongside its `call` (runtime evaluation) in one object, by original design (see BuiltinFunction's
 * own doc comment) - so this file, alongside every builtin's actual runtime behavior, also owns
 * `checkCall`, and shared/clegCheck.ts imports BUILTIN_FUNCTIONS from here for that half. This is a
 * real (non-type-only) circular import - shared/clegCheck.ts's own typecheckCleg is imported back
 * into this file (typecheckClegAsBoard/runClegProgram re-typecheck before running) - safe here
 * because every use on both sides happens inside a function body, never at module-top-level
 * evaluation time, so by the time either is actually called both modules have already finished
 * initializing (see shared/types.ts's own top comment for this codebase's general policy on
 * avoiding circular imports, and why a deferred-use cycle like this one doesn't run into the hazard
 * that policy is about).
 */

import {
    BoardArgType, numArg, csvArg, parseBoardArgToken,
    makeBoardEdge, makeBoardSimplex, makeBoardQuad, Embedding, simpType, simpN,
    type BoardArgEntry, type BoardConfig, type BoardEdge, type BoardSimplex, type BoardQuad,
    type Selector, type SelectorType, type SelectedVals, type BoardModifier,
    type FormSelector, type LocalReplaceSelector,
} from './types.js';
import {
    PrescribedBoard, PrescribedBoardMap, PrescribedBoardFns, product, applyModifiers,
    make, nodeInducedSubgraph, edgeInducedSubgraph, nodeEdgeInducedSubgraph, stringBoard,
} from './boardConfig.js';
import {
    ClegRandom, randomlyRemove, randomlyTake, compareIndexLists, parseSelector, parseNodeSelector,
    parseEdgeSelector, parseTriangleSelector, parseQuadSelector, parseSimpSelector, selectNode, selectEdge,
    selectTriangle, selectSimp, selectQuad,
} from './selector.js';
import { rasterizeString, getFont } from './glyphRaster.js';
import { zeroAdj } from './topology.js';
import {
    type ClegType, type ClegValue, SET_ELEM_KINDS, typeEquals, typeToString, clegValueType,
    clegSetKey, makeClegSet, BINARY_OPERATOR_OVERLOADS, type ProdSelector,
    type FunctionDecl, type Block, type Stmt, type Expr, type ClegProgram,
} from './clegBase.js';
import { parseCleg } from './clegParser.js';
import { typecheckCleg } from './clegCheck.js';

// ── Predefined (board-construction) functions ─────────────────────────────────

function argTypeToClegType(t: BoardArgType): ClegType {
    switch (t) {
        case BoardArgType.Number: return { kind: 'number' };
        case BoardArgType.CommaSeparatedNumbers: return { kind: 'array', elem: { kind: 'number' } };
        case BoardArgType.ZeroOneList: return { kind: 'string' };
    }
}

function valueToBoardArgEntry(argType: BoardArgType, val: ClegValue): BoardArgEntry {
    switch (argType) {
        case BoardArgType.Number:
            if (val.kind !== 'number') throw new Error(`cleg: expected a number argument, got ${typeToString(clegValueType(val))}`);
            return numArg(val.value);
        case BoardArgType.CommaSeparatedNumbers:
            if (val.kind !== 'array' || val.elem.kind !== 'number')
                throw new Error(`cleg: expected a number[] argument, got ${typeToString(clegValueType(val))}`);
            return csvArg(val.value.map(v => (v as { kind: 'number'; value: number }).value));
        case BoardArgType.ZeroOneList:
            if (val.kind !== 'string') throw new Error(`cleg: expected a string argument, got ${typeToString(clegValueType(val))}`);
            // Reuses shared/types.ts's own ZeroOneList validation (rejects anything but a string of
            // 0/1 characters) rather than re-implementing it here.
            return parseBoardArgToken(BoardArgType.ZeroOneList, val.value);
    }
}

export interface FunctionSignature { params: ClegType[]; returnType: ClegType; }

/**
 * A callable built into the language itself, as opposed to one of `program`'s own function
 * declarations (which always have a fixed FunctionSignature - see shared/clegCheck.ts's own
 * FuncTable). Covers two rather different kinds of builtin under one shape:
 *   - the fixed-signature per-prescribed-board constructors (`menger`, `rect`, `cublat`, ...) -
 *     `checkCall` here is just fixedSignature(...)'s own arg-count/arg-type check against a fixed
 *     ClegType[]/ClegType, built once per PrescribedBoardMap entry below.
 *   - the small set of generic functions (currently just `len`) whose result type can depend on the
 *     actual argument types at a call site, so a fixed ClegType[]/ClegType can't describe them -
 *     `checkCall` is hand-written per function instead.
 * Both live in one flat BUILTIN_FUNCTIONS table, checked before `program`'s own functions in
 * checkExpr/evalExpr's CallExpr cases, and reserved against user redeclaration in typecheckCleg -
 * from a cleg program's own point of view there's no distinction between the two kinds.
 */
export interface BuiltinFunction {
    /** Validates `argTypes` (throwing descriptively on a bad arg count/type) and returns the call's
     * result type. */
    checkCall: (callee: string, argTypes: ClegType[]) => ClegType;
    /** `globals` is only ever needed by a builtin that calls a `func`-typed argument back (e.g.
     * subHcublatB's own `cond`, via callUserFunction) or draws randomness (`globals.random` - the
     * random selectors/builtins and every board modifier that evaluates a selector) - every other
     * builtin's own `call` simply ignores it, which TypeScript allows (a function declared with fewer
     * parameters than a call signature requires is still a valid implementation of it). */
    call: (args: ClegValue[], globals: GlobalInfo) => ClegValue;
}

/** Builds a BuiltinFunction's own checkCall from a fixed ClegType[] -> ClegType signature - shares
 * the arg-count/arg-type checking logic with shared/clegCheck.ts's own user-function CallExpr case
 * (see checkExpr there) rather than duplicating it. */
function fixedSignature(params: ClegType[], returnType: ClegType): BuiltinFunction['checkCall'] {
    return (callee, argTypes) => {
        if (argTypes.length !== params.length)
            throw new Error(`cleg: '${callee}' expects ${params.length} argument(s), got ${argTypes.length}`);
        argTypes.forEach((t, i) => {
            if (!typeEquals(t, params[i]))
                throw new Error(`cleg: '${callee}' argument ${i + 1}: expected ${typeToString(params[i])}, got ${typeToString(t)}`);
        });
        return returnType;
    };
}

export const BUILTIN_FUNCTIONS: Record<string, BuiltinFunction> = {};

// One builtin per shared/boardConfig.ts's own PrescribedBoardMap/PrescribedBoardFns entry, named
// after PrescribedBoardMap's own cleg-name field (e.g. "mengerB", "rectB" - already carrying its own
// trailing "B", so no name-mangling happens here) - built generically from that existing table
// (rather than one hand-written cleg function per board type) so this list never drifts out of sync
// with it. The "B" suffix (baked into PrescribedBoardMap itself) keeps every one of these names
// clear of TYPE_KEYWORDS by construction (rather than special-casing the one existing collision,
// "tri" vs. the `tri` triangle-value type - a future board name could collide too, e.g. "mod" or
// "egr").
for (const [pbKey, [argTypes, clegName]] of
    Object.entries(PrescribedBoardMap) as [string, [BoardArgType[], string, string, string]][]) {
    const pb = Number(pbKey) as PrescribedBoard;
    BUILTIN_FUNCTIONS[clegName] = {
        checkCall: fixedSignature(argTypes.map(argTypeToClegType), { kind: 'egr' }),
        call: (args: ClegValue[]): ClegValue =>
            ({ kind: 'egr', value: PrescribedBoardFns[pb](...argTypes.map((t, i) => valueToBoardArgEntry(t, args[i]))) }),
    };
}

// `len`: an array's or set's length, as a `number` - its one argument may be an array or set of
// any element type, which a fixedSignature(...) can't express (there's no "any" ClegType), hence
// the hand-written checkCall/call pair here instead.
BUILTIN_FUNCTIONS['len'] = {
    checkCall(callee, argTypes) {
        if (argTypes.length !== 1)
            throw new Error(`cleg: '${callee}' expects 1 argument(s), got ${argTypes.length}`);
        if (argTypes[0].kind !== 'array' && argTypes[0].kind !== 'set')
            throw new Error(
                `cleg: '${callee}' argument 1: expected an array or set, got ${typeToString(argTypes[0])}`);
        return { kind: 'number' };
    },
    call(args) {
        const v = args[0] as { kind: 'array' | 'set'; elem: ClegType; value: ClegValue[] };
        return { kind: 'number', value: v.value.length };
    },
};

// `has(x, e)`: whether `x` (a `T[]` or `T{}`) contains `e` (a `T`), as a `bool` - like `len`, its
// result depends on the actual argument types (here, argument 2's own required type, taken from
// argument 1's element type), hence the hand-written checkCall/call pair. `T` is restricted to
// SET_ELEM_KINDS (number/string/bool/edge/simp/quad) for BOTH `T[]` and `T{}` - even though an
// array's own element type is normally unrestricted, nothing outside SET_ELEM_KINDS has a defined
// equality in this language (e.g. `egr`: "no natural equality/hashing for a whole board", see
// shared/clegBase.ts's own top comment on SET_ELEM_KINDS), so `has` can't be given a well-defined
// meaning for one either. Compares by clegSetKey, the same equality every set operation already uses.
function hasCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'array' && argTypes[0].kind !== 'set')
        throw new Error(
            `cleg: '${callee}' argument 1: expected an array or set, got ${typeToString(argTypes[0])}`);
    const elem = (argTypes[0] as { elem: ClegType }).elem;
    if (!SET_ELEM_KINDS.has(elem.kind))
        throw new Error(
            `cleg: '${callee}' argument 1: element type ${typeToString(elem)} has no defined equality - only ` +
            `number/string/bool/edge/simp/quad elements are supported`);
    if (!typeEquals(argTypes[1], elem))
        throw new Error(
            `cleg: '${callee}' argument 2: expected ${typeToString(elem)} (the element type of argument 1), got ` +
            `${typeToString(argTypes[1])}`);
    return { kind: 'bool' };
}
BUILTIN_FUNCTIONS['has'] = {
    checkCall: hasCheckCall,
    call(args) {
        const container = args[0] as { kind: 'array' | 'set'; elem: ClegType; value: ClegValue[] };
        const key = clegSetKey(args[1]);
        return { kind: 'bool', value: container.value.some(v => clegSetKey(v) === key) };
    },
};

// `toSet(arr)`: `T[] -> T{}` for any T with a defined equality (SET_ELEM_KINDS, same restriction
// as `has` above) - deduplicates via makeClegSet, the same helper every other set-building
// operation (set literals, setUnion, ...) already uses, so duplicate elements collapse the same way
// they would anywhere else a T{} is built.
function toSetCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1)
        throw new Error(`cleg: '${callee}' expects 1 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'array')
        throw new Error(`cleg: '${callee}' argument 1: expected an array, got ${typeToString(argTypes[0])}`);
    const elem = (argTypes[0] as { elem: ClegType }).elem;
    if (!SET_ELEM_KINDS.has(elem.kind))
        throw new Error(
            `cleg: '${callee}' argument 1: element type ${typeToString(elem)} has no defined equality - only ` +
            `number/string/bool/edge/simp/quad elements are supported`);
    return { kind: 'set', elem };
}
BUILTIN_FUNCTIONS['toSet'] = {
    checkCall: toSetCheckCall,
    call: ([arr]) => {
        const a = arr as { elem: ClegType; value: ClegValue[] };
        return makeClegSet(a.elem, a.value);
    },
};

// `randRmN`/`randRmP`: both `(T{}, number) -> T{}`, differing only in how the second argument
// becomes a removal count - share this one checkCall rather than duplicating its arg-count/
// arg-type checks. Like `len`, their result type depends on the actual argument type (here, the
// whole input set type passes through unchanged), so they need a hand-written checkCall rather
// than fixedSignature(...).
function randRmCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 1: expected a set, got ${typeToString(argTypes[0])}`);
    if (argTypes[1].kind !== 'number')
        throw new Error(`cleg: '${callee}' argument 2: expected number, got ${typeToString(argTypes[1])}`);
    return argTypes[0];
}

// The canonical order the four builtins below put a set's elements in before handing them to
// randomlyRemove()/randomlyTake() (see randomlyRemove's own doc comment on why) - every element of
// one set shares a SET_ELEM_KINDS kind, compared by value: numbers numerically, strings by UTF-16
// code unit, false before true, edge/simp/quad by their own canonical node fields.
function compareClegSetElems(a: ClegValue, b: ClegValue): number {
    const order = <T>(x: T, y: T) => (x < y ? -1 : x > y ? 1 : 0);
    switch (a.kind) {
        case 'number': return order(a.value, (b as { value: number }).value);
        case 'string': return order(a.value, (b as { value: string }).value);
        case 'bool': return order(Number(a.value), Number((b as { value: boolean }).value));
        case 'edge': {
            const y = (b as { value: BoardEdge }).value;
            return compareIndexLists([a.value.n1, a.value.n2], [y.n1, y.n2]);
        }
        case 'simp': return compareIndexLists(a.value.nodes, (b as { value: BoardSimplex }).value.nodes);
        case 'quad': {
            const x = a.value, y = (b as { value: BoardQuad }).value;
            return compareIndexLists([x.n1, x.n2, x.n3, x.n4], [y.n1, y.n2, y.n3, y.n4]);
        }
        default:
            // Unreachable in a program that has passed typecheckCleg - see clegSetKey's own default.
            throw new Error(`cleg: '${a.kind}' cannot be a set element`);
    }
}

// Randomly (uniformly) removes `count` elements from a set of any element type, mirroring
// shared/selector.ts's own `(rrmn <num> SEL)` selector semantics - reuses that file's own
// randomlyRemove() rather than reimplementing the same partial shuffle.
BUILTIN_FUNCTIONS['randRmN'] = {
    checkCall: randRmCheckCall,
    call(args, { random }) {
        const s = args[0] as { kind: 'set'; elem: ClegType; value: ClegValue[] };
        const count = (args[1] as { value: number }).value;
        if (!Number.isInteger(count) || count < 0)
            throw new Error(`cleg: 'randRmN' count must be a nonnegative integer, got ${count}`);
        return { kind: 'set', elem: s.elem, value: randomlyRemove(s.value, count, compareClegSetElems, random) };
    },
};

// Randomly removes a fixed portion of a set - `frac` (a nonnegative float, not necessarily <= 1)
// times the set's own size, rounded down - mirroring shared/selector.ts's own `(rrmp <num> SEL)`
// exactly (including that a `frac` big enough to exceed the set's size just empties it, via
// randomlyRemove's own clamp, same as rrmp's own behavior).
BUILTIN_FUNCTIONS['randRmP'] = {
    checkCall: randRmCheckCall,
    call(args, { random }) {
        const s = args[0] as { kind: 'set'; elem: ClegType; value: ClegValue[] };
        const frac = (args[1] as { value: number }).value;
        if (!Number.isFinite(frac) || frac < 0)
            throw new Error(`cleg: 'randRmP' portion must be a nonnegative number, got ${frac}`);
        return {
            kind: 'set', elem: s.elem,
            value: randomlyRemove(s.value, Math.floor(frac * s.value.length), compareClegSetElems, random),
        };
    },
};

// `randTakeN`/`randTakeP`: the take-instead-of-remove counterparts of randRmN/randRmP just above -
// same (T{}, number) -> T{} shape (reuses randRmCheckCall), same wording of every check, but calls
// shared/selector.ts's own randomlyTake() instead of randomlyRemove(), so `count`/`frac` picks how
// many elements are KEPT rather than how many are dropped.
BUILTIN_FUNCTIONS['randTakeN'] = {
    checkCall: randRmCheckCall,
    call(args, { random }) {
        const s = args[0] as { kind: 'set'; elem: ClegType; value: ClegValue[] };
        const count = (args[1] as { value: number }).value;
        if (!Number.isInteger(count) || count < 0)
            throw new Error(`cleg: 'randTakeN' count must be a nonnegative integer, got ${count}`);
        return { kind: 'set', elem: s.elem, value: randomlyTake(s.value, count, compareClegSetElems, random) };
    },
};

BUILTIN_FUNCTIONS['randTakeP'] = {
    checkCall: randRmCheckCall,
    call(args, { random }) {
        const s = args[0] as { kind: 'set'; elem: ClegType; value: ClegValue[] };
        const frac = (args[1] as { value: number }).value;
        if (!Number.isFinite(frac) || frac < 0)
            throw new Error(`cleg: 'randTakeP' portion must be a nonnegative number, got ${frac}`);
        return {
            kind: 'set', elem: s.elem,
            value: randomlyTake(s.value, Math.floor(frac * s.value.length), compareClegSetElems, random),
        };
    },
};

// The ClegType 'kind' a set of SelectorType `k` is made of - 'node' selections are plain numbers
// (node indices), 'edge'/'quad' match their own SelectorType name exactly, and any 'simp N'
// selection is made of 'simp'-kind elements (simp's own ClegType is erased - see its own doc
// comment - so this alone can't distinguish which N; resolveSelectorArg below checks that
// separately, against the actual VALUES, once it also knows the wanted N). Shared by
// resolveSelectorArg below (which needs to validate a `set`-typed selector argument against an
// already-known wantKind) and Selector's own 'raw' variant (shared/types.ts), which this builds.
function selectorSetElemKind(k: SelectorType): ClegType['kind'] {
    if (k === 'node') return 'number';
    if (k === 'edge' || k === 'quad') return k;
    return 'simp';
}

// Unwraps a `set` ClegValue's own elements into the matching SelectedVals branch - `kind` must
// already be known to match the set's own elem type (checked by resolveSelectorArg's caller before
// this runs). 'node' collects into a real Set<number> (numbers have genuine equality); the other
// kinds stay plain arrays, matching SelectedVals' own doc comment on why.
function setValueToSelectedVals(kind: SelectorType, values: ClegValue[]): SelectedVals {
    if (kind === 'node') return { kind: 'node', value: new Set(values.map(v => (v as { value: number }).value)) };
    if (kind === 'edge') return { kind: 'edge', value: values.map(v => (v as { value: BoardEdge }).value) };
    if (kind === 'quad') return { kind: 'quad', value: values.map(v => (v as { value: BoardQuad }).value) };
    return { kind: 'simp', n: simpN(kind)!, value: values.map(v => (v as { value: BoardSimplex }).value) };
}

// Resolves a nis/eis/triangleForm/quadForm-style "selector-like" argument into a real Selector -
// a `sel` value (its actual kind checked against `wantKind` at runtime, since 'sel' carries no kind
// at the type level - see ClegType's own 'sel' doc comment), a `string` (parsed via `parseFn`,
// following shared/selector.ts's own grammar exactly), or a `set` (of the ClegType matching
// `wantKind` - see selectorSetElemKind - wrapped directly into a `raw` Selector, no parsing
// involved). Shared by every builtin that accepts this shape, so the "string, sel, or set - kind-
// checked" logic exists in exactly one place.
function resolveSelectorArg(
    callee: string, arg: ClegValue, wantKind: SelectorType, parseFn: (s: string) => Selector,
): Selector {
    if (arg.kind === 'string') return parseFn(arg.value);
    if (arg.kind === 'set') {
        if (arg.elem.kind !== selectorSetElemKind(wantKind))
            throw new Error(
                `cleg: '${callee}' expects a ${wantKind} selector, got a set of ${typeToString(arg.elem)}`);
        // simp's own ClegType is erased (no arity - see its own doc comment), so unlike edge/quad,
        // matching elem.kind alone doesn't guarantee every element is actually simp `wantN` - each
        // element's own real arity (BoardSimplex.nodes.length - 1) is checked directly instead.
        const wantN = simpN(wantKind);
        if (wantN !== null)
            for (const v of arg.value) {
                const actualN = (v as { value: BoardSimplex }).value.nodes.length - 1;
                if (actualN !== wantN)
                    throw new Error(
                        `cleg: '${callee}' expects a set of simp ${wantN} elements, got one of arity ${actualN}`);
            }
        return { op: 'raw', type: wantKind, items: setValueToSelectedVals(wantKind, arg.value) };
    }
    const sel = arg as { kind: 'sel'; selType: SelectorType; value: Selector };
    if (sel.selType !== wantKind)
        throw new Error(`cleg: '${callee}' expects a ${wantKind} selector, got a '${sel.selType}' selector`);
    return sel.value;
}

const NUMBER_TYPE: ClegType = { kind: 'number' };
const STRING_TYPE: ClegType = { kind: 'string' };
// Exported for shared/clegCheck.ts's own typecheckCleg, which needs a harmless placeholder
// ClegType to pass as checkStmt's own `returnType` param while checking a TopStmt (never actually
// read there, since a TopStmt is never a ReturnStmt).
export const EGR_TYPE: ClegType = { kind: 'egr' };
// The one ClegType for a simp value of any arity - see its own doc comment (shared/clegBase.ts) on
// why it carries no `n`. Shared by mkTri/mkSimp/selectTriangle/selectSimp below.
const SIMP_TYPE: ClegType = { kind: 'simp' };

// `strB(str, fontName, hScale, vScale)`: mirrors shared/boardConfig.ts's stringBoard() - a genuine
// board constructor, but hand-registered here (rather than folded into the PrescribedBoardMap loop
// above) since its own `str`/`fontName` arguments are arbitrary strings, a shape BoardArgType has no
// case for (Number/CommaSeparatedNumbers/ZeroOneList only).
BUILTIN_FUNCTIONS['strB'] = {
    checkCall: fixedSignature([STRING_TYPE, STRING_TYPE, NUMBER_TYPE, NUMBER_TYPE], EGR_TYPE),
    call: ([str, fontName, hScale, vScale]) => ({
        kind: 'egr',
        value: stringBoard(
            (str as { value: string }).value,
            (fontName as { value: string }).value,
            (hScale as { value: number }).value,
            (vScale as { value: number }).value,
        ),
    }),
};

const BOOL_TYPE: ClegType = { kind: 'bool' };
const BOOL_ROW_TYPE: ClegType = { kind: 'array', elem: BOOL_TYPE };
const BOOL_GRID_TYPE: ClegType = { kind: 'array', elem: BOOL_ROW_TYPE };

// `rasterizeString(str, fontName, hScale, vScale)`: mirrors shared/glyphRaster.ts's
// rasterizeString() - the same rendering strB/stringBoard build a board from, but returned directly
// as a bool[][] bitmap (`grid[row][col]`, row 0 at the top - see rasterizeString's own doc comment)
// rather than turned into a board, so a cleg program can inspect/combine it itself before deciding
// what (if anything) to build from it.
BUILTIN_FUNCTIONS['rasterizeString'] = {
    checkCall: fixedSignature([STRING_TYPE, STRING_TYPE, NUMBER_TYPE, NUMBER_TYPE], BOOL_GRID_TYPE),
    call: ([str, fontName, hScale, vScale]) => {
        const bitmap = rasterizeString(
            getFont((fontName as { value: string }).value),
            (str as { value: string }).value,
            (hScale as { value: number }).value,
            (vScale as { value: number }).value,
        );
        return {
            kind: 'array', elem: BOOL_ROW_TYPE,
            value: bitmap.map((row): ClegValue => ({
                kind: 'array', elem: BOOL_TYPE,
                value: row.map((b): ClegValue => ({ kind: 'bool', value: b })),
            })),
        };
    },
};

// `randInt(a, b)`: an integer drawn uniformly from a..b inclusive - one draw from `random`, scaled
// the same way randomlyRemove()/randomlyTake() scale their own draws. Both arguments must be
// integers with a <= b, checked at evaluation time like range's own integer checks.
BUILTIN_FUNCTIONS['randInt'] = {
    checkCall: fixedSignature([NUMBER_TYPE, NUMBER_TYPE], NUMBER_TYPE),
    call(args, { random }) {
        const a = (args[0] as { value: number }).value;
        const b = (args[1] as { value: number }).value;
        [a, b].forEach((n, i) => {
            if (!Number.isInteger(n))
                throw new Error(`cleg: 'randInt' argument ${i + 1} must be an integer, got ${n}`);
        });
        if (a > b)
            throw new Error(`cleg: 'randInt' requires a <= b, got ${a} > ${b}`);
        return { kind: 'number', value: a + Math.floor(random.next() * (b - a + 1)) };
    },
};

// `abs(x)`/`sqrt(x)`: fixed-signature `number -> number`, built with fixedSignature(...) like
// mkEdge/mkTri/mkQuad below. `sqrt` throws at evaluation time for a negative `x` (not statically
// knowable from `number`'s type alone) rather than returning NaN, matching every other cleg
// evaluation-time validity check (e.g. requireRepeatCount's own nonnegative-integer requirement).
BUILTIN_FUNCTIONS['abs'] = {
    checkCall: fixedSignature([NUMBER_TYPE], NUMBER_TYPE),
    call: ([x]) => ({ kind: 'number', value: Math.abs((x as { value: number }).value) }),
};
BUILTIN_FUNCTIONS['sqrt'] = {
    checkCall: fixedSignature([NUMBER_TYPE], NUMBER_TYPE),
    call: ([x]) => {
        const v = (x as { value: number }).value;
        if (v < 0) throw new Error(`cleg: 'sqrt' argument must be nonnegative, got ${v}`);
        return { kind: 'number', value: Math.sqrt(v) };
    },
};
// `trunc(x)`/`round(x)`: fixed-signature `number -> number` like abs above - Math.trunc/Math.round
// are both already total (defined and finite for every finite `x`), so neither needs a validity
// check the way sqrt's own negative-input case does.
BUILTIN_FUNCTIONS['trunc'] = {
    checkCall: fixedSignature([NUMBER_TYPE], NUMBER_TYPE),
    call: ([x]) => ({ kind: 'number', value: Math.trunc((x as { value: number }).value) }),
};
BUILTIN_FUNCTIONS['round'] = {
    checkCall: fixedSignature([NUMBER_TYPE], NUMBER_TYPE),
    call: ([x]) => ({ kind: 'number', value: Math.round((x as { value: number }).value) }),
};
// `pow(a, b)`: a^b, fixed-signature (number, number) -> number like abs/sqrt above.
BUILTIN_FUNCTIONS['pow'] = {
    checkCall: fixedSignature([NUMBER_TYPE, NUMBER_TYPE], NUMBER_TYPE),
    call: ([a, b]) => ({
        kind: 'number',
        value: Math.pow((a as { value: number }).value, (b as { value: number }).value),
    }),
};

// `sin`/`cos`/`tan`/`cot`/`sec`/`csc`: fixed-signature `number -> number` (radians), like abs/sqrt/
// pow above - cot/sec/csc are each the reciprocal of tan/cos/sin respectively, built straight from
// Math.tan/Math.cos/Math.sin rather than a separate identity; a zero denominator (e.g. csc(0)) is
// left to produce Infinity, same as pow's own unchecked division-like edge cases (e.g. pow(0, -1)),
// rather than singled out for a thrown error the way sqrt's negative-input case is.
function trigFn(f: (x: number) => number): BuiltinFunction {
    return {
        checkCall: fixedSignature([NUMBER_TYPE], NUMBER_TYPE),
        call: ([x]) => ({ kind: 'number', value: f((x as { value: number }).value) }),
    };
}
BUILTIN_FUNCTIONS['sin'] = trigFn(Math.sin);
BUILTIN_FUNCTIONS['cos'] = trigFn(Math.cos);
BUILTIN_FUNCTIONS['tan'] = trigFn(Math.tan);
BUILTIN_FUNCTIONS['cot'] = trigFn(x => 1 / Math.tan(x));
BUILTIN_FUNCTIONS['sec'] = trigFn(x => 1 / Math.cos(x));
BUILTIN_FUNCTIONS['csc'] = trigFn(x => 1 / Math.sin(x));

// `max(a, b, ...)`/`min(a, b, ...)`: either one-or-more `number` arguments, or a single `number[]`
// argument - two rather different call shapes sharing one result type (`number`), hence the
// hand-written checkCall rather than fixedSignature(...). The array form's own nonemptiness can't
// be checked here (an array's length isn't known until evaluation), so a zero-argument call is
// rejected right away (neither shape accepts it), while a zero-*length* array is only caught at
// evaluation time, in the `call` below.
function minMaxCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length === 1 && argTypes[0].kind === 'array' && (argTypes[0] as { elem: ClegType }).elem.kind === 'number')
        return NUMBER_TYPE;
    if (argTypes.length >= 1 && argTypes.every(t => t.kind === 'number'))
        return NUMBER_TYPE;
    throw new Error(
        `cleg: '${callee}' expects one or more number arguments, or a single number[] argument, got (` +
        `${argTypes.map(typeToString).join(', ')})`);
}
// Builds max/min's own `call`, parameterized by `reduce` (Math.max/Math.min) and `name` (for the
// empty-array error message, since `call` itself isn't handed the callee name).
function makeMinMax(name: string, reduce: (a: number, b: number) => number): BuiltinFunction {
    return {
        checkCall: minMaxCheckCall,
        call(args) {
            let nums: number[];
            if (args.length === 1 && args[0].kind === 'array') {
                const arr = args[0] as { kind: 'array'; elem: ClegType; value: ClegValue[] };
                if (arr.value.length === 0)
                    throw new Error(`cleg: '${name}' requires a nonempty array, got an empty array`);
                nums = arr.value.map(v => (v as { kind: 'number'; value: number }).value);
            } else {
                nums = args.map(v => (v as { kind: 'number'; value: number }).value);
            }
            return { kind: 'number', value: nums.reduce(reduce) };
        },
    };
}
BUILTIN_FUNCTIONS['max'] = makeMinMax('max', (a, b) => Math.max(a, b));
BUILTIN_FUNCTIONS['min'] = makeMinMax('min', (a, b) => Math.min(a, b));

// `range(stop)`/`range(start, stop)`/`range(start, stop, step)`: builds a number[] with the same
// semantics as Python's range() - start defaults to 0, step defaults to 1, stop is exclusive.
// Variable-arity (1 to 3 args) like mkFormSel/formModCheckCall above, rather than fixedSignature(
// ...). Every argument must be an integer, and step must be nonzero - neither is statically
// knowable from `number`'s type alone, so (like sqrt's own nonnegativity check) both are checked
// at evaluation time instead.
function rangeCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length < 1 || argTypes.length > 3)
        throw new Error(`cleg: '${callee}' expects 1 to 3 argument(s), got ${argTypes.length}`);
    argTypes.forEach((t, i) => {
        if (t.kind !== 'number')
            throw new Error(`cleg: '${callee}' argument ${i + 1} must be a number, got ${typeToString(t)}`);
    });
    return { kind: 'array', elem: NUMBER_TYPE };
}
BUILTIN_FUNCTIONS['range'] = {
    checkCall: rangeCheckCall,
    call(args) {
        const nums = args.map(a => (a as { value: number }).value);
        nums.forEach((n, i) => {
            if (!Number.isInteger(n))
                throw new Error(`cleg: 'range' argument ${i + 1} must be an integer, got ${n}`);
        });
        const [start, stop, step] =
            nums.length === 1 ? [0, nums[0]!, 1] :
            nums.length === 2 ? [nums[0]!, nums[1]!, 1] :
            [nums[0]!, nums[1]!, nums[2]!];
        if (step === 0)
            throw new Error(`cleg: 'range' step must not be zero`);
        const values: ClegValue[] = [];
        if (step > 0)
            for (let n = start; n < stop; n += step) values.push({ kind: 'number', value: n });
        else
            for (let n = start; n > stop; n += step) values.push({ kind: 'number', value: n });
        return { kind: 'array', elem: NUMBER_TYPE, value: values };
    },
};

// `mkEdge`/`mkTri`/`mkQuad`: build an edge/simp/quad from node indices, canonicalized exactly as
// shared/types.ts's own makeBoardEdge/makeBoardSimplex/makeBoardQuad do (mkQuad's arguments must
// already be in cycle order, same requirement as makeBoardQuad's own - see its doc comment). All
// three are fixed-signature (number, ..., number) -> edge/simp/quad, so they're built with
// fixedSignature(...) like the board constructors above rather than needing a hand-written
// checkCall - mkTri is kept as fixed-3-argument sugar for mkSimp (below).
BUILTIN_FUNCTIONS['mkEdge'] = {
    checkCall: fixedSignature([NUMBER_TYPE, NUMBER_TYPE], { kind: 'edge' }),
    call: ([a, b]) => ({
        kind: 'edge',
        value: makeBoardEdge((a as { value: number }).value, (b as { value: number }).value),
    }),
};
BUILTIN_FUNCTIONS['mkTri'] = {
    checkCall: fixedSignature([NUMBER_TYPE, NUMBER_TYPE, NUMBER_TYPE], SIMP_TYPE),
    call: ([a, b, c]) => ({
        kind: 'simp',
        value: makeBoardSimplex(
            [(a as { value: number }).value, (b as { value: number }).value, (c as { value: number }).value]),
    }),
};
// `mkSimp(n1, ..., nK)`: builds a simp (K-1)-simplex from K >= 3 node indices - the general
// counterpart of mkTri above. Its own arity is only ever known at the VALUE level
// (BoardSimplex.nodes.length) - the return ClegType is always the same erased SIMP_TYPE regardless
// of K, which is exactly what lets this accept any K >= 3 with one hand-written checkCall rather
// than needing a family of fixed-arity builtins (see shared/clegBase.ts's own top comment on why
// simp's ClegType is erased).
function mkSimpCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length < 3)
        throw new Error(`cleg: '${callee}' expects at least 3 arguments (a simplex needs >= 2 arity, i.e. >= 3 nodes), got ${argTypes.length}`);
    argTypes.forEach((t, i) => {
        if (t.kind !== 'number')
            throw new Error(`cleg: '${callee}' argument ${i + 1} must be a number, got ${typeToString(t)}`);
    });
    return SIMP_TYPE;
}
BUILTIN_FUNCTIONS['mkSimp'] = {
    checkCall: mkSimpCheckCall,
    call: (args) => {
        const nodes = args.map(a => (a as { value: number }).value);
        return { kind: 'simp', value: makeBoardSimplex(nodes) };
    },
};
BUILTIN_FUNCTIONS['mkQuad'] = {
    checkCall: fixedSignature([NUMBER_TYPE, NUMBER_TYPE, NUMBER_TYPE, NUMBER_TYPE], { kind: 'quad' }),
    call: ([a, b, c, d]) => ({
        kind: 'quad',
        value: makeBoardQuad(
            (a as { value: number }).value, (b as { value: number }).value,
            (c as { value: number }).value, (d as { value: number }).value),
    }),
};

// `prod(a, b)`: the graph (tensor) product of two boards - shared/boardConfig.ts's own product(),
// fixed-signature (egr, egr) -> egr like mkEdge/mkTri/mkQuad above.
BUILTIN_FUNCTIONS['prod'] = {
    checkCall: fixedSignature([EGR_TYPE, EGR_TYPE], { kind: 'egr' }),
    call: ([a, b]) => ({
        kind: 'egr',
        value: product((a as { value: BoardConfig }).value, (b as { value: BoardConfig }).value),
    }),
};

// `mkSel(X)`: builds a selector from X - a `string` (parsed via selector.ts's own context-free
// parseSelector, whichever kind it turns out to be bottom-up - see that file's own top comment) or a
// `set` (of number/edge/simp/quad, wrapped into a `raw` Selector, its own kind read off the set's own
// element type), resolved via resolveAnyKindSelectorArg below exactly like psBase's own selector
// argument - there's no separate `kind` argument anymore, since a Selector already self-describes its
// own kind, so reading it off X directly replaces the old design where mkSel had to be told which
// kind to parse X as. For "every object of some kind K", pass the text "(all K)" directly rather than
// omitting an argument - there's no longer a second, optional argument to omit either. Hand-written
// checkCall (rather than fixedSignature(...)) since X's own accepted type isn't just one fixed
// ClegType, and `sel` isn't parameterized by kind at the type level (see ClegType's own 'sel' doc
// comment).
function mkSelCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1)
        throw new Error(`cleg: '${callee}' expects 1 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'string' && argTypes[0].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 1: expected string or set, got ${typeToString(argTypes[0])}`);
    return { kind: 'sel' };
}
BUILTIN_FUNCTIONS['mkSel'] = {
    checkCall: mkSelCheckCall,
    call: ([arg]) => {
        const sel = resolveAnyKindSelectorArg('mkSel', arg);
        return { kind: 'sel', selType: sel.type, value: sel };
    },
};

const MOD_TYPE: ClegType = { kind: 'mod' };

// `rectify`/`truncate`/`globalCentralize`: zero-argument BoardModifier constructors, one per
// shared/types.ts's own like-named BoardModifier kind - build the value directly (`{ kind: 'X' }`)
// rather than calling shared/boardConfig.ts's own rectify()/truncate()/globalCentralize() (those
// APPLY a modifier to a board immediately; these instead build the modifier value itself, to be
// applied later - see shared/clegBase.ts's own top comment on the `mod` type).
BUILTIN_FUNCTIONS['rectify'] = {
    checkCall: fixedSignature([], MOD_TYPE),
    call: () => ({ kind: 'mod', value: { kind: 'Rectify' } }),
};
BUILTIN_FUNCTIONS['truncate'] = {
    checkCall: fixedSignature([], MOD_TYPE),
    call: () => ({ kind: 'mod', value: { kind: 'Truncate' } }),
};
BUILTIN_FUNCTIONS['globalCentralize'] = {
    checkCall: fixedSignature([], MOD_TYPE),
    call: () => ({ kind: 'mod', value: { kind: 'GlobalCentralize' } }),
};

// `edgeSplit`/`mergeClose`/`scale`: one-number-argument BoardModifier constructors, same
// "build the value, don't apply it" rationale as rectify/globalCentralize above.
BUILTIN_FUNCTIONS['edgeSplit'] = {
    checkCall: fixedSignature([NUMBER_TYPE], MOD_TYPE),
    call: ([n]) => ({ kind: 'mod', value: { kind: 'EdgeSplit', splitN: (n as { value: number }).value } }),
};
BUILTIN_FUNCTIONS['mergeClose'] = {
    checkCall: fixedSignature([NUMBER_TYPE], MOD_TYPE),
    call: ([d]) => ({ kind: 'mod', value: { kind: 'MergeClose', dist: (d as { value: number }).value } }),
};
BUILTIN_FUNCTIONS['scale'] = {
    checkCall: fixedSignature([NUMBER_TYPE], MOD_TYPE),
    call: ([f]) => ({ kind: 'mod', value: { kind: 'Scale', factor: (f as { value: number }).value } }),
};

// `nis(X)`/`eis(X)`: build a NodeInducedSubgraph/EdgeInducedSubgraph BoardModifier - `X` (a `sel` or
// `string`, resolved via resolveSelectorArg above) becomes that modifier's own `sel: Selector`
// field. Same family as triangleForm/quadForm just below (construct the value, don't apply it), but
// simpler - no `w`, and the selector is mandatory rather than optional (NodeInducedSubgraph/
// EdgeInducedSubgraph's own `sel` field isn't `?`). Unlike a `number{}`/`edge{}` set (nis/eis's own
// earlier, since-removed third accepted shape), there's no Selector grammar production for "exactly
// this literal set of nodes/edges" (see shared/clegBase.ts's own top comment history), so a real
// NodeInducedSubgraph/EdgeInducedSubgraph modifier value can only ever hold a genuine Selector.
function inducedSubgraphModCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1)
        throw new Error(`cleg: '${callee}' expects 1 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'sel' && argTypes[0].kind !== 'string' && argTypes[0].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 1: expected sel, string, or set, got ${typeToString(argTypes[0])}`);
    return MOD_TYPE;
}
BUILTIN_FUNCTIONS['nis'] = {
    checkCall: inducedSubgraphModCheckCall,
    call: ([arg]) => (
        { kind: 'mod', value: { kind: 'NodeInducedSubgraph', sel: resolveSelectorArg('nis', arg, 'node', parseNodeSelector) } }
    ),
};
BUILTIN_FUNCTIONS['eis'] = {
    checkCall: inducedSubgraphModCheckCall,
    call: ([arg]) => (
        { kind: 'mod', value: { kind: 'EdgeInducedSubgraph', sel: resolveSelectorArg('eis', arg, 'edge', parseEdgeSelector) } }
    ),
};

const EDGE_TYPE: ClegType = { kind: 'edge' };
const QUAD_TYPE: ClegType = { kind: 'quad' };

// `selectNode(X, bc)`/`selectEdge(X, bc)`/`selectTriangle(X, bc)`/`selectQuad(X, bc)`/
// `selectSimp(X, bc)`: evaluates a selector (`X`, a `sel`, `string`, or `set` - resolved via
// resolveSelectorArg/resolveAnyKindSelectorArg above, same convention as nis/eis/triangleForm/
// quadForm) against a real board `bc`, returning the exact set of nodes/edges/triangles/quads/
// simplices it selects (shared/selector.ts's own selectNode/selectEdge/selectTriangle/selectQuad/
// selectSimp do the actual work) - unlike nis/eis (which build a NodeInducedSubgraph/
// EdgeInducedSubgraph BoardModifier to apply LATER via modify(...)), this evaluates the selector
// immediately against a real board and hands back the result as an ordinary cleg set, so a program
// can inspect/combine/count (len) it directly. `selectNode`/`selectEdge`/`selectTriangle`/
// `selectQuad` are one builtin per FIXED kind (rather than a single overloaded name) because `sel`'s
// own ClegType carries no kind at the type level (see shared/clegBase.ts's own top comment) -
// checkCall only ever sees argument TYPES, never runtime values, so there's no way for one
// `select(X, bc)` to know ahead of time which of number{}/edge{}/simp{}/quad{} it should return.
// `selectSimp` sidesteps this differently: it accepts ANY simp arity (X's own Selector.type, read
// off the actual text/value, decides which), and can do this specifically because simp's own
// ClegType is erased (no `n` - see its own doc comment) - the return type is always the same
// `simp{}` regardless of which arity X turns out to select, so there's no "which of several
// possible types" ambiguity for checkCall to resolve in the first place.
function selectSetCheckCall(elemType: ClegType): BuiltinFunction['checkCall'] {
    return (callee, argTypes) => {
        if (argTypes.length !== 2)
            throw new Error(`cleg: '${callee}' expects 2 argument(s), got ${argTypes.length}`);
        if (argTypes[0].kind !== 'sel' && argTypes[0].kind !== 'string' && argTypes[0].kind !== 'set')
            throw new Error(`cleg: '${callee}' argument 1: expected sel, string, or set, got ${typeToString(argTypes[0])}`);
        if (argTypes[1].kind !== 'egr')
            throw new Error(`cleg: '${callee}' argument 2: expected egr, got ${typeToString(argTypes[1])}`);
        return { kind: 'set', elem: elemType };
    };
}
BUILTIN_FUNCTIONS['selectNode'] = {
    checkCall: selectSetCheckCall(NUMBER_TYPE),
    call: ([arg, egrVal], { random }) => {
        const sel = resolveSelectorArg('selectNode', arg, 'node', parseNodeSelector);
        const bc = (egrVal as { value: BoardConfig }).value;
        const nodes = [...selectNode(bc.adj, bc.emb.pos, sel, random)].map((n): ClegValue => ({ kind: 'number', value: n }));
        return makeClegSet(NUMBER_TYPE, nodes);
    },
};
BUILTIN_FUNCTIONS['selectEdge'] = {
    checkCall: selectSetCheckCall(EDGE_TYPE),
    call: ([arg, egrVal], { random }) => {
        const sel = resolveSelectorArg('selectEdge', arg, 'edge', parseEdgeSelector);
        const bc = (egrVal as { value: BoardConfig }).value;
        const edges = selectEdge(bc.adj, bc.emb.pos, sel, random).map((e): ClegValue => ({ kind: 'edge', value: e }));
        return makeClegSet(EDGE_TYPE, edges);
    },
};
BUILTIN_FUNCTIONS['selectTriangle'] = {
    checkCall: selectSetCheckCall(SIMP_TYPE),
    call: ([arg, egrVal], { random }) => {
        const sel = resolveSelectorArg('selectTriangle', arg, simpType(2), parseTriangleSelector);
        const bc = (egrVal as { value: BoardConfig }).value;
        const tris = selectTriangle(bc.adj, bc.emb.pos, sel, random).map((t): ClegValue => ({ kind: 'simp', value: t }));
        return makeClegSet(SIMP_TYPE, tris);
    },
};
// `selectSimp(X, bc)`: the general, any-arity counterpart of selectTriangle above - X is resolved
// via resolveAnyKindSelectorArg (like mkSel/form/centralize), whichever arity its own text/value
// turns out to be, then checked (at evaluation time, not statically - see this section's own top
// comment) to actually be SOME simp N and not e.g. a node/edge/quad selector.
BUILTIN_FUNCTIONS['selectSimp'] = {
    checkCall: selectSetCheckCall(SIMP_TYPE),
    call: ([arg, egrVal], { random }) => {
        const sel = resolveAnyKindSelectorArg('selectSimp', arg);
        if (simpN(sel.type) === null)
            throw new Error(`cleg: 'selectSimp' expects a simp selector, got a '${sel.type}' selector`);
        const bc = (egrVal as { value: BoardConfig }).value;
        const simps = selectSimp(bc.adj, bc.emb.pos, sel, random).map((t): ClegValue => ({ kind: 'simp', value: t }));
        return makeClegSet(SIMP_TYPE, simps);
    },
};
BUILTIN_FUNCTIONS['selectQuad'] = {
    checkCall: selectSetCheckCall(QUAD_TYPE),
    call: ([arg, egrVal], { random }) => {
        const sel = resolveSelectorArg('selectQuad', arg, 'quad', parseQuadSelector);
        const bc = (egrVal as { value: BoardConfig }).value;
        const quads = selectQuad(bc.adj, bc.emb.pos, sel, random).map((q): ClegValue => ({ kind: 'quad', value: q }));
        return makeClegSet(QUAD_TYPE, quads);
    },
};

// `triangleForm(w, [selArg])`/`quadForm(w, [selArg])`/`quadDiagForm(w, [selArg])`/
// `quadKnightForm(w, [selArg])`/`quadBishopForm(w, [selArg])`: builds a TriangleForm/QuadForm/
// QuadDiagForm/QuadKnightForm/QuadBishopForm BoardModifier - `selArg` (a `sel`, `string`, or `set`,
// resolved via resolveSelectorArg) restricts which triangles/quads get replaced, mirroring each
// kind's own optional `sel?: Selector` field exactly - omitted, every one found gets replaced.
// Variable-arity (1 or 2 args) rather than fixedSignature(...), to mirror that optionality exactly.
function formModCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1 && argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 1 or 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'number')
        throw new Error(`cleg: '${callee}' argument 1: expected number, got ${typeToString(argTypes[0])}`);
    if (argTypes.length === 2 && argTypes[1].kind !== 'sel' && argTypes[1].kind !== 'string' && argTypes[1].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 2: expected sel, string, or set, got ${typeToString(argTypes[1])}`);
    return MOD_TYPE;
}
BUILTIN_FUNCTIONS['triangleForm'] = {
    checkCall: formModCheckCall,
    call: (args) => {
        const w = (args[0] as { value: number }).value;
        if (args.length === 1) return { kind: 'mod', value: { kind: 'TriangleForm', w } };
        const sel = resolveSelectorArg('triangleForm', args[1], simpType(2), parseTriangleSelector);
        return { kind: 'mod', value: { kind: 'TriangleForm', w, sel } };
    },
};
BUILTIN_FUNCTIONS['quadForm'] = {
    checkCall: formModCheckCall,
    call: (args) => {
        const w = (args[0] as { value: number }).value;
        if (args.length === 1) return { kind: 'mod', value: { kind: 'QuadForm', w } };
        const sel = resolveSelectorArg('quadForm', args[1], 'quad', parseQuadSelector);
        return { kind: 'mod', value: { kind: 'QuadForm', w, sel } };
    },
};
BUILTIN_FUNCTIONS['quadDiagForm'] = {
    checkCall: formModCheckCall,
    call: (args) => {
        const w = (args[0] as { value: number }).value;
        if (args.length === 1) return { kind: 'mod', value: { kind: 'QuadDiagForm', w } };
        const sel = resolveSelectorArg('quadDiagForm', args[1], 'quad', parseQuadSelector);
        return { kind: 'mod', value: { kind: 'QuadDiagForm', w, sel } };
    },
};
BUILTIN_FUNCTIONS['quadKnightForm'] = {
    checkCall: formModCheckCall,
    call: (args) => {
        const w = (args[0] as { value: number }).value;
        if (args.length === 1) return { kind: 'mod', value: { kind: 'QuadKnightForm', w } };
        const sel = resolveSelectorArg('quadKnightForm', args[1], 'quad', parseQuadSelector);
        return { kind: 'mod', value: { kind: 'QuadKnightForm', w, sel } };
    },
};
BUILTIN_FUNCTIONS['quadBishopForm'] = {
    checkCall: formModCheckCall,
    call: (args) => {
        const w = (args[0] as { value: number }).value;
        if (args.length === 1) return { kind: 'mod', value: { kind: 'QuadBishopForm', w } };
        const sel = resolveSelectorArg('quadBishopForm', args[1], 'quad', parseQuadSelector);
        return { kind: 'mod', value: { kind: 'QuadBishopForm', w, sel } };
    },
};

const FORMSEL_TYPE: ClegType = { kind: 'formsel' };

// The 5 real FormSelector branches, as their own cleg-facing type strings - lowercase-first, same
// convention LRS_TYPE_STRINGS below uses.
type FormSelTypeString = 'triForm' | 'quadForm' | 'quadDiagForm' | 'quadKnightForm' | 'quadBishopForm';
const FORMSEL_TYPE_STRINGS: readonly FormSelTypeString[] =
    ['triForm', 'quadForm', 'quadDiagForm', 'quadKnightForm', 'quadBishopForm'];
function isFormSelTypeString(s: string): s is FormSelTypeString {
    return (FORMSEL_TYPE_STRINGS as readonly string[]).includes(s);
}
const FORMSEL_KIND_OF: Record<FormSelTypeString, FormSelector['kind']> = {
    triForm: 'TriForm',
    quadForm: 'QuadForm',
    quadDiagForm: 'QuadDiagForm',
    quadKnightForm: 'QuadKnightForm',
    quadBishopForm: 'QuadBishopForm',
};

// `mkFormSel(typeStr, selArg?)`: builds a `formsel` value (a FormSelector - see shared/types.ts's own
// doc comment) of the branch named by `typeStr` ("triForm", "quadForm", "quadDiagForm",
// "quadKnightForm", or "quadBishopForm") -
// `selArg` (a `sel`, `string`, or `set`, resolved via resolveAnyKindSelectorArg since the wanted
// kind depends on `typeStr`'s own runtime value, not something checkCall can see ahead of time)
// restricts which faces it names; omitted, every one found is named. `typeStr`'s own validity, and
// whether `selArg` actually matches the kind `typeStr` implies (simp 2 for "triForm", quad for every
// other type string), are only checked at evaluation time - checkCall only ever sees
// `typeStr`'s TYPE (string), never its runtime value (same reason mkLRS's own `typeStr` above can't
// be validated statically either).
function mkFormSelCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1 && argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 1 or 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'string')
        throw new Error(`cleg: '${callee}' argument 1: expected string, got ${typeToString(argTypes[0])}`);
    if (argTypes.length === 2 && argTypes[1].kind !== 'sel' && argTypes[1].kind !== 'string' && argTypes[1].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 2: expected sel, string, or set, got ${typeToString(argTypes[1])}`);
    return FORMSEL_TYPE;
}
BUILTIN_FUNCTIONS['mkFormSel'] = {
    checkCall: mkFormSelCheckCall,
    call: (args) => {
        const typeStr = (args[0] as { value: string }).value;
        if (!isFormSelTypeString(typeStr))
            throw new Error(`cleg: 'mkFormSel' argument 1: unknown form selector type '${typeStr}' - expected one of ${FORMSEL_TYPE_STRINGS.join('/')}`);
        const sel = args.length === 2 ? resolveAnyKindSelectorArg('mkFormSel', args[1]) : undefined;
        const wantType = typeStr === 'triForm' ? simpType(2) : 'quad';
        if (sel && sel.type !== wantType)
            throw new Error(`cleg: 'mkFormSel' expects a ${typeStr === 'triForm' ? 'triangle (simp 2)' : 'quad'} selector for '${typeStr}', got a '${sel.type}' selector`);
        return { kind: 'formsel', value: { kind: FORMSEL_KIND_OF[typeStr], sel } };
    },
};

// `form(w, formsel[])`: builds a Form BoardModifier - `w` (the shared lattice width) plus an array of
// `formsel` values (each built by mkFormSel above), mirroring genericForm's own (bc, w, sels)
// signature (genericForm itself accepts an empty `sels` as a no-op). A plain `formsel[]` array
// parameter (fixedSignature(...), same as `localReplace`'s own `lrs[]`) rather than variadic raw
// selector arguments - every `formsel` argument here already shares the exact same type, so (unlike
// the old design, back when a bare `sel`/`string`/`set` argument's own tri-or-quad kind could only be
// checked at evaluation time) there's no longer any reason for `form` to accept anything BUT an
// array of already-kind-tagged values.
BUILTIN_FUNCTIONS['form'] = {
    checkCall: fixedSignature([NUMBER_TYPE, { kind: 'array', elem: FORMSEL_TYPE }], MOD_TYPE),
    call: ([wVal, selsVal]) => {
        const w = (wVal as { value: number }).value;
        const sels = (selsVal as { value: ClegValue[] }).value.map(v => (v as { value: FormSelector }).value);
        return { kind: 'mod', value: { kind: 'Form', w, sels } };
    },
};

const LRS_TYPE: ClegType = { kind: 'lrs' };

// The 5 real LocalReplaceSelector branches, as their own cleg-facing type strings - lowercase-first,
// matching cleg's own general "identifiers/keywords start lowercase" convention (unlike the internal
// LocalReplaceSelector['kind'] tags themselves, which stay PascalCase like every other BoardModifier
// kind - see LRS_KIND_OF below for the mapping between the two). `simpCentralize`/`simpCentering`
// deliberately carry no arity of their own here (unlike LocalReplaceSelector's own `n` field) - see
// mkLRS's own doc comment for why.
type LRSTypeString = 'quadCentralize' | 'quadCentering' | 'quadOctarize' | 'simpCentralize' | 'simpCentering';
const LRS_TYPE_STRINGS: readonly LRSTypeString[] =
    ['quadCentralize', 'quadCentering', 'quadOctarize', 'simpCentralize', 'simpCentering'];
function isLRSTypeString(s: string): s is LRSTypeString {
    return (LRS_TYPE_STRINGS as readonly string[]).includes(s);
}
// Maps each cleg-facing LRS type string to its own LocalReplaceSelector['kind'] tag - split into a
// Quad-family and a Simp-family map (rather than one Record<LRSTypeString, ...>) purely so mkLRS's
// own call() below, once it's branched on which family typeStr is, gets back a properly narrowed
// LocalReplaceSelector['kind'] subset instead of the full 5-kind union.
const QUAD_LRS_KIND_OF: Record<'quadCentralize' | 'quadCentering' | 'quadOctarize', 'QuadCentralize' | 'QuadCentering' | 'QuadOctarize'> = {
    quadCentralize: 'QuadCentralize',
    quadCentering: 'QuadCentering',
    quadOctarize: 'QuadOctarize',
};
const SIMP_LRS_KIND_OF: Record<'simpCentralize' | 'simpCentering', 'SimpCentralize' | 'SimpCentering'> = {
    simpCentralize: 'SimpCentralize',
    simpCentering: 'SimpCentering',
};

// `mkLRS(typeStr, selArg?)`: builds an `lrs` value (a LocalReplaceSelector - see shared/types.ts's
// own doc comment and shared/clegBase.ts's own top comment on why this is a separate step from
// building the actual `mod`) of the branch named by `typeStr` (one of LRS_TYPE_STRINGS above) -
// `selArg` (a `sel`, `string`, or `set`, resolved via resolveAnyKindSelectorArg since the wanted kind
// depends on `typeStr`'s own runtime value, not something checkCall can see ahead of time) restricts
// which faces it names; omitted, every one found is named - EXCEPT for `simpCentralize`/
// `simpCentering`, whose own simplex arity (LocalReplaceSelector's own `n` field) is read off
// `selArg`'s own resolved kind (`simpN(sel.type)`) rather than a separate numeric argument, so
// `selArg` is only truly optional for the three Quad-family types - omitting it for a Simp-family
// `typeStr` throws at evaluation time (there's nothing left to infer `n` from). `typeStr`'s own
// validity is likewise only checked at evaluation time - checkCall only ever sees its TYPE (string),
// never its runtime value (same reason mkSimp/simpCentralize's own `n` above can't be validated
// statically either).
function mkLRSCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1 && argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 1 or 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'string')
        throw new Error(`cleg: '${callee}' argument 1: expected string, got ${typeToString(argTypes[0])}`);
    if (argTypes.length === 2 && argTypes[1].kind !== 'sel' && argTypes[1].kind !== 'string' && argTypes[1].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 2: expected sel, string, or set, got ${typeToString(argTypes[1])}`);
    return LRS_TYPE;
}
BUILTIN_FUNCTIONS['mkLRS'] = {
    checkCall: mkLRSCheckCall,
    call: (args) => {
        const typeStr = (args[0] as { value: string }).value;
        if (!isLRSTypeString(typeStr))
            throw new Error(`cleg: 'mkLRS' argument 1: unknown lrs type '${typeStr}' - expected one of ${LRS_TYPE_STRINGS.join('/')}`);
        const sel = args.length === 2 ? resolveAnyKindSelectorArg('mkLRS', args[1]) : undefined;
        if (typeStr === 'simpCentralize' || typeStr === 'simpCentering') {
            if (!sel)
                throw new Error(`cleg: 'mkLRS' requires argument 2 for '${typeStr}', to infer its own simplex arity from`);
            const n = simpN(sel.type);
            if (n === null)
                throw new Error(`cleg: 'mkLRS' expects a simp selector for '${typeStr}', got a '${sel.type}' selector`);
            return { kind: 'lrs', value: { kind: SIMP_LRS_KIND_OF[typeStr], n, sel } };
        }
        if (sel && sel.type !== 'quad')
            throw new Error(`cleg: 'mkLRS' expects a quad selector for '${typeStr}', got a '${sel.type}' selector`);
        return { kind: 'lrs', value: { kind: QUAD_LRS_KIND_OF[typeStr], sel } };
    },
};

// `localReplace(lrs[])`: builds a LocalReplace BoardModifier from an array of `lrs` values (each
// built by mkLRS above) - the one builtin that turns a list of `lrs` into the actual `mod`, mirroring
// shared/boardConfig.ts's own genericLocalReplace(bc, selectors) signature. Unlike `form`/the old
// `centralize` (variadic, since each of THEIR own selector arguments can be a genuinely different
// type - sel/string/set - which a single array literal can't hold), every `lrs` argument here already
// shares the exact same type, so a plain `lrs[]` array parameter (fixedSignature(...), same as
// `modify`'s own `mod[]`) is both simpler and the more directly analogous precedent - localReplace's
// job is structurally identical to modify's: bundle N same-typed values into one next step.
BUILTIN_FUNCTIONS['localReplace'] = {
    checkCall: fixedSignature([{ kind: 'array', elem: LRS_TYPE }], MOD_TYPE),
    call: ([lrsVal]) => {
        const selectors = (lrsVal as { value: ClegValue[] }).value.map(v => (v as { value: LocalReplaceSelector }).value);
        return { kind: 'mod', value: { kind: 'LocalReplace', selectors } };
    },
};

// `quadCentralize([selArg])`/`quadCentering([selArg])`/`quadOctarize([selArg])`/
// `simpCentralize(n[, selArg])`/`simpCentering(n[, selArg])`/`triCentralize([selArg])`/
// `triCentering([selArg])`: one-step shortcuts, each building a LocalReplace `mod` directly for its
// own single fixed shape - exactly `localReplace([mkLRS("...", selArg)])` (or, for the Simp-family
// two, `localReplace([mkLRS("...", selArg-carrying-arity-n)])`), skipping the `lrs`/`localReplace`
// step entirely, the same "just build the mod, no separate combinator step" convenience
// `triangleForm`/`quadForm` already have over genericForm/`form`. `quadCentering`/`simpCentering`/
// `triCentering` build the same hub-and-spoke shape as `quadCentralize`/`simpCentralize`/
// `triCentralize`, except the selected face's own original edges are dropped rather than kept (see
// LocalReplaceSelector's own doc comment, shared/types.ts). `triCentralize`/`triCentering` are
// `simpCentralize`/`simpCentering`'s own fixed-n=2 special cases, kept as their own named builtins
// for backward compatibility.
function localReplaceModCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 0 && argTypes.length !== 1)
        throw new Error(`cleg: '${callee}' expects 0 or 1 argument(s), got ${argTypes.length}`);
    if (argTypes.length === 1 && argTypes[0].kind !== 'sel' && argTypes[0].kind !== 'string' && argTypes[0].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 1: expected sel, string, or set, got ${typeToString(argTypes[0])}`);
    return MOD_TYPE;
}
function oneShapeMod(kind: 'QuadCentralize' | 'QuadCentering' | 'QuadOctarize', sel?: Selector): ClegValue {
    return { kind: 'mod', value: { kind: 'LocalReplace', selectors: [{ kind, sel }] } };
}
BUILTIN_FUNCTIONS['quadCentralize'] = {
    checkCall: localReplaceModCheckCall,
    call: (args) => oneShapeMod('QuadCentralize',
        args.length === 1 ? resolveSelectorArg('quadCentralize', args[0], 'quad', parseQuadSelector) : undefined),
};
BUILTIN_FUNCTIONS['quadCentering'] = {
    checkCall: localReplaceModCheckCall,
    call: (args) => oneShapeMod('QuadCentering',
        args.length === 1 ? resolveSelectorArg('quadCentering', args[0], 'quad', parseQuadSelector) : undefined),
};
BUILTIN_FUNCTIONS['quadOctarize'] = {
    checkCall: localReplaceModCheckCall,
    call: (args) => oneShapeMod('QuadOctarize',
        args.length === 1 ? resolveSelectorArg('quadOctarize', args[0], 'quad', parseQuadSelector) : undefined),
};

function simpCentralizeModCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 1 && argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 1 or 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'number')
        throw new Error(`cleg: '${callee}' argument 1: expected number, got ${typeToString(argTypes[0])}`);
    if (argTypes.length === 2 && argTypes[1].kind !== 'sel' && argTypes[1].kind !== 'string' && argTypes[1].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 2: expected sel, string, or set, got ${typeToString(argTypes[1])}`);
    return MOD_TYPE;
}
function oneShapeSimpMod(kind: 'SimpCentralize' | 'SimpCentering', n: number, sel?: Selector): ClegValue {
    return { kind: 'mod', value: { kind: 'LocalReplace', selectors: [{ kind, n, sel }] } };
}
BUILTIN_FUNCTIONS['simpCentralize'] = {
    checkCall: simpCentralizeModCheckCall,
    call: (args) => {
        const n = (args[0] as { value: number }).value;
        const sel = args.length === 2
            ? resolveSelectorArg('simpCentralize', args[1], simpType(n), (s) => parseSimpSelector(n, s)) : undefined;
        return oneShapeSimpMod('SimpCentralize', n, sel);
    },
};
BUILTIN_FUNCTIONS['simpCentering'] = {
    checkCall: simpCentralizeModCheckCall,
    call: (args) => {
        const n = (args[0] as { value: number }).value;
        const sel = args.length === 2
            ? resolveSelectorArg('simpCentering', args[1], simpType(n), (s) => parseSimpSelector(n, s)) : undefined;
        return oneShapeSimpMod('SimpCentering', n, sel);
    },
};
BUILTIN_FUNCTIONS['triCentralize'] = {
    checkCall: localReplaceModCheckCall,
    call: (args) => oneShapeSimpMod('SimpCentralize', 2,
        args.length === 1 ? resolveSelectorArg('triCentralize', args[0], simpType(2), parseTriangleSelector) : undefined),
};
BUILTIN_FUNCTIONS['triCentering'] = {
    checkCall: localReplaceModCheckCall,
    call: (args) => oneShapeSimpMod('SimpCentering', 2,
        args.length === 1 ? resolveSelectorArg('triCentering', args[0], simpType(2), parseTriangleSelector) : undefined),
};

// `modify(mods, bc)`: applies every modifier in `mods`, in order, to `bc` - shared/boardConfig.ts's
// own applyModifiers(), the one builtin that actually turns a list of `mod` values into a
// transformed board (every rectify/edgeSplit/.../form/nis/eis builtin above only constructs an
// opaque `mod` value, never applies one). `mods` is a plain array (`mod[]`), not a set - modifiers
// are meaningfully ordered and can repeat (e.g. `[scale(2), scale(2)]` is not the same as one
// `scale(4)`), neither of which a set would preserve.
BUILTIN_FUNCTIONS['modify'] = {
    checkCall: fixedSignature([{ kind: 'array', elem: MOD_TYPE }, EGR_TYPE], EGR_TYPE),
    call: ([modsVal, egrVal], { random }) => {
        const mods = (modsVal as { value: ClegValue[] }).value.map(v => (v as { value: BoardModifier }).value);
        const bc = (egrVal as { value: BoardConfig }).value;
        return { kind: 'egr', value: applyModifiers(bc, mods, random) };
    },
};

// ── multiProd: N-ary Cartesian board product, restricted by a ProdSelector ────

const PSEL_TYPE: ClegType = { kind: 'psel' };

// Inverse of selectorSetElemKind above, for the three ClegType kinds it CAN determine purely from
// the type - used only by resolveAnyKindSelectorArg below, which (unlike resolveSelectorArg) has no
// fixed wantKind of its own to check a set's element type against, so it has to recover a
// SelectorType FROM the set's own element type instead. A 'simp'-kind element is handled separately
// there (see its own comment) - simp's own ClegType is erased (no arity - see its own doc comment),
// so unlike node/edge/quad, `kind === 'simp'` alone can't determine which SelectorType (simp2 vs
// simp3 vs ...) it corresponds to; only the set's own actual VALUES can.
function selectorTypeBySetElem(elem: ClegType): SelectorType | null {
    if (elem.kind === 'number') return 'node';
    if (elem.kind === 'edge' || elem.kind === 'quad') return elem.kind;
    return null;
}

// Resolves a selector argument whose own kind isn't fixed ahead of the call (mkSel/form/psBase) into
// a real Selector - a `sel` value (used directly, whatever SelectorType it is), a `string` (parsed via
// selector.ts's own context-free parseSelector, whichever kind the text itself turns out to be -
// unlike resolveSelectorArg's own string case, which parses against one fixed wantKind), or a `set`
// (of number/edge/simp/quad, wrapped into a `raw` Selector the same way resolveSelectorArg's own
// `set` case does). For a set of simp values specifically, the arity can't be read off the set's own
// (erased) elem type - it's read off the first VALUE's own actual arity instead, and every other
// value is checked to share it (a set genuinely mixing arities has no single SelectorType to report
// as, so it's rejected here rather than silently picking one).
function resolveAnyKindSelectorArg(callee: string, arg: ClegValue): Selector {
    if (arg.kind === 'sel') return arg.value;
    if (arg.kind === 'string') return parseSelector((arg as { value: string }).value);
    if (arg.kind === 'set') {
        if (arg.elem.kind === 'simp') {
            if (arg.value.length === 0)
                throw new Error(
                    `cleg: '${callee}': an empty simp{} set's own arity can't be determined - pass a ` +
                    `non-empty set, a string, or a sel value instead`);
            const n = (arg.value[0] as { value: BoardSimplex }).value.nodes.length - 1;
            for (const v of arg.value) {
                const actualN = (v as { value: BoardSimplex }).value.nodes.length - 1;
                if (actualN !== n)
                    throw new Error(
                        `cleg: '${callee}': a simp{} set must have uniform arity - got both simp ${n} ` +
                        `and simp ${actualN}`);
            }
            const wantKind = simpType(n);
            return { op: 'raw', type: wantKind, items: setValueToSelectedVals(wantKind, arg.value) };
        }
        const wantKind = selectorTypeBySetElem(arg.elem);
        if (!wantKind)
            throw new Error(
                `cleg: '${callee}': a selector set must be a set of number/edge/simp/quad, got a set of ${typeToString(arg.elem)}`);
        return { op: 'raw', type: wantKind, items: setValueToSelectedVals(wantKind, arg.value) };
    }
    throw new Error(`cleg: '${callee}': expected sel, string, or set, got ${typeToString(clegValueType(arg))}`);
}

function psBaseCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 2)
        throw new Error(`cleg: '${callee}' expects 2 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'number')
        throw new Error(`cleg: '${callee}' argument 1: expected number, got ${typeToString(argTypes[0])}`);
    if (argTypes[1].kind !== 'sel' && argTypes[1].kind !== 'string' && argTypes[1].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 2: expected sel, string, or set, got ${typeToString(argTypes[1])}`);
    return PSEL_TYPE;
}
// `psAll()`: every node of the full product, unrestricted - see ProdSelector's own 'all' doc
// comment.
BUILTIN_FUNCTIONS['psAll'] = {
    checkCall: fixedSignature([], PSEL_TYPE),
    call: () => ({ kind: 'psel', value: { op: 'all' } }),
};

// `psBase(number, X)`: "every full-product node whose `number`-th coordinate is kept by X, every
// other coordinate unrestricted" - see ProdSelector's own doc comment for what X may be. X is a
// `sel`, a bare `string` (parsed via resolveAnyKindSelectorArg below - kind inferred bottom-up from
// the text itself, same as form/mkSel), or a `set`.
BUILTIN_FUNCTIONS['psBase'] = {
    checkCall: psBaseCheckCall,
    call: ([numberVal, arg]) => {
        const number = (numberVal as { value: number }).value;
        if (!Number.isInteger(number) || number < 0)
            throw new Error(`cleg: psBase: number must be a nonnegative integer, got ${number}`);
        const sel = resolveAnyKindSelectorArg('psBase', arg);
        return { kind: 'psel', value: { op: 'base', number, sel } };
    },
};

function psBaseNECheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 3)
        throw new Error(`cleg: '${callee}' expects 3 argument(s), got ${argTypes.length}`);
    if (argTypes[0].kind !== 'number')
        throw new Error(`cleg: '${callee}' argument 1: expected number, got ${typeToString(argTypes[0])}`);
    if (argTypes[1].kind !== 'sel' && argTypes[1].kind !== 'string' && argTypes[1].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 2: expected sel, string, or set, got ${typeToString(argTypes[1])}`);
    if (argTypes[2].kind !== 'sel' && argTypes[2].kind !== 'string' && argTypes[2].kind !== 'set')
        throw new Error(`cleg: '${callee}' argument 3: expected sel, string, or set, got ${typeToString(argTypes[2])}`);
    return PSEL_TYPE;
}
// `psBaseNE(number, nodeX, edgeX)`: like `psBase` above, but takes two selectors instead of one -
// `nodeX` (a node selector) and `edgeX` (an edge selector), each resolved against its own FIXED
// wantKind (resolveSelectorArg, same as nis/eis - unlike `psBase`'s own single, any-kind argument)
// rather than either accepting whatever kind the value turns out to be. The restricted board is
// edgeX's own edge-induced subgraph, plus whichever extra nodes nodeX selects (see
// restrictBoardByNodeAndEdgeSelector) - a node nodeX selects survives even with no kept incident
// edge.
BUILTIN_FUNCTIONS['psBaseNE'] = {
    checkCall: psBaseNECheckCall,
    call: ([numberVal, nodeArg, edgeArg]) => {
        const number = (numberVal as { value: number }).value;
        if (!Number.isInteger(number) || number < 0)
            throw new Error(`cleg: psBaseNE: number must be a nonnegative integer, got ${number}`);
        const nodeSel = resolveSelectorArg('psBaseNE', nodeArg, 'node', parseNodeSelector);
        const edgeSel = resolveSelectorArg('psBaseNE', edgeArg, 'edge', parseEdgeSelector);
        return { kind: 'psel', value: { op: 'baseNE', number, nodeSel, edgeSel } };
    },
};

// `psUnion(items)`/`psInter(items)`: fixed-signature (psel[] -> psel) - a plain array, not a set,
// mirroring modify's own mods array (see its own doc comment) and the underlying Selector grammar's
// own (union SEL...)/(inter SEL...), which are similarly plain lists.
BUILTIN_FUNCTIONS['psUnion'] = {
    checkCall: fixedSignature([{ kind: 'array', elem: PSEL_TYPE }], PSEL_TYPE),
    call: ([itemsVal]) => ({
        kind: 'psel',
        value: {
            op: 'union',
            items: (itemsVal as { value: ClegValue[] }).value.map(v => (v as { value: ProdSelector }).value),
        },
    }),
};
BUILTIN_FUNCTIONS['psInter'] = {
    checkCall: fixedSignature([{ kind: 'array', elem: PSEL_TYPE }], PSEL_TYPE),
    call: ([itemsVal]) => ({
        kind: 'psel',
        value: {
            op: 'inter',
            items: (itemsVal as { value: ClegValue[] }).value.map(v => (v as { value: ProdSelector }).value),
        },
    }),
};
// `psDiff(a, b)`: fixed-signature (psel, psel -> psel).
BUILTIN_FUNCTIONS['psDiff'] = {
    checkCall: fixedSignature([PSEL_TYPE, PSEL_TYPE], PSEL_TYPE),
    call: ([a, b]) => ({
        kind: 'psel',
        value: {
            op: 'diff',
            a: (a as { value: ProdSelector }).value,
            b: (b as { value: ProdSelector }).value,
        },
    }),
};

// Fixed once per multiProd call, from `boards`' own ORIGINAL (unrestricted) sizes: `Ns[k]` is
// boards[k]'s own node count, and `stride[k]` lets any tuple of per-board node indices flatten
// to/from one "original" flat index into the full (never fully materialized)
// Ns[0] x Ns[1] x ... x Ns[N-1] product space - the one shared universe every ProdSelector
// combinator (psUnion/psInter/psDiff) has to combine its own operands against. This has to be fixed
// UP FRONT, before any psBase/psUnion/psInter/psDiff runs: two differently-restricted intermediate
// boards (e.g. one psBase restricting board 0, another restricting board 1) would otherwise have no
// common index space to combine against at all.
interface FullProductIndex { Ns: number[]; stride: number[]; total: number; }

function makeFullProductIndex(boards: BoardConfig[]): FullProductIndex {
    const Ns = boards.map(b => b.N);
    const stride = new Array<number>(Ns.length);
    stride[Ns.length - 1] = 1;
    for (let k = Ns.length - 2; k >= 0; k--) stride[k] = stride[k + 1] * Ns[k + 1];
    const total = Ns.reduce((p, n) => p * n, 1);
    return { Ns, stride, total };
}

function fullIndexOf(fpi: FullProductIndex, tuple: number[]): number {
    return tuple.reduce((sum, n, k) => sum + n * fpi.stride[k], 0);
}

function tupleOfFullIndex(fpi: FullProductIndex, idx: number): number[] {
    return fpi.Ns.map((n, k) => Math.floor(idx / fpi.stride[k]) % n);
}

// Restricts `board` (always boards[psel.number], see evalProdSelector's own 'base' case) to just
// the nodes `sel` keeps - nodeInducedSubgraph directly for a node selector, or (mirroring
// edgeInducedSubgraph's own "which nodes survive" rule) the nodes touched by at least one selected
// edge for an edge selector. Returns the restricted board AND which of `board`'s own ORIGINAL node
// indices survived, in the same ascending order nodeInducedSubgraph/edgeInducedSubgraph themselves
// compact to - evalProdSelector's own full-product index bookkeeping needs that mapping to place
// the restricted board's own local nodes back into the fixed full index space (FullProductIndex).
// Throws for any SelectorType other than node/edge - unlike psBase itself (which accepts any
// SelectorType at the data-structure level - see ProdSelector's own doc comment), multiProd's own
// evaluation requires node or edge specifically, since there's no other sensible way to turn a
// tri/quad selection into "which nodes of this one factor board survive".
function restrictBoardBySelector(
    board: BoardConfig, sel: Selector, random: ClegRandom,
): { bc: BoardConfig; survivors: number[] } {
    if (sel.type === 'node') {
        const kept = selectNode(board.adj, board.emb.pos, sel, random);
        return { bc: nodeInducedSubgraph(board, kept), survivors: [...kept].sort((a, b) => a - b) };
    }
    if (sel.type === 'edge') {
        const edges = selectEdge(board.adj, board.emb.pos, sel, random);
        const kept = new Set(edges.flatMap(e => [e.n1, e.n2]));
        return { bc: edgeInducedSubgraph(board, edges), survivors: [...kept].sort((a, b) => a - b) };
    }
    throw new Error(
        `cleg: multiProd: psBase's own selector must be a node or edge selector, got a '${sel.type}' selector`);
}

// psBaseNE's own restriction (evalProdSelector's own 'baseNE' case) - unlike restrictBoardBySelector
// above (one selector, kind decides the whole strategy), `nodeSel`/`edgeSel` are already fixed to
// node/edge respectively (checked by psBaseNE's own resolveSelectorArg calls, not here), so there's
// no kind dispatch: the restricted board is always edgeSel's own edge-induced subgraph, plus
// whichever extra nodes nodeSel selects (see nodeEdgeInducedSubgraph) - a node nodeSel selects
// survives even with no kept incident edge, unlike a bare edge selector's own restriction.
function restrictBoardByNodeAndEdgeSelector(
    board: BoardConfig, nodeSel: Selector, edgeSel: Selector, random: ClegRandom,
): { bc: BoardConfig; survivors: number[] } {
    const extraNodes = selectNode(board.adj, board.emb.pos, nodeSel, random);
    const edges = selectEdge(board.adj, board.emb.pos, edgeSel, random);
    const kept = new Set(extraNodes);
    for (const e of edges) { kept.add(e.n1); kept.add(e.n2); }
    return { bc: nodeEdgeInducedSubgraph(board, extraNodes, edges), survivors: [...kept].sort((a, b) => a - b) };
}

// Every original flat index, 0..fpi.total-1 - the universal set 'all' and 'inter' (with zero
// operands) both denote (see ProdSelector's own doc comment on why those two coincide).
// Canonical (order-independent) string key for an edge between two ORIGINAL flat indices - the
// representation every combinator below actually tracks edges in (a Set<string>, alongside each
// node set's own Set<number>), so an edge a selector deliberately DROPS (psBaseNE's own `edgeSel`,
// or an edge-typed psBase whose selector excludes an edge between two otherwise-surviving nodes)
// stays dropped through psUnion/psInter/psDiff - unlike the old design (see this section's own git
// history), which tracked only node survival and re-derived every edge from `boards[k]`'s own
// ORIGINAL, unrestricted adjacency, silently reinstating any edge a selector had excluded the moment
// it was combined with another selector.
function edgeKey(a: number, b: number): string {
    return a < b ? `${a},${b}` : `${b},${a}`;
}

// The exact edge set a `{ bc, origIndex }` result denotes, in ORIGINAL-flat-index terms (`bc`'s own
// local adjacency, translated back via `origIndex` the same way its own node set already is) -
// how every combinator below reads an operand's own edges, instead of re-deriving them from
// `boards[k]`'s own unrestricted adjacency.
function originalEdgeKeysOf(bc: BoardConfig, origIndex: number[]): Set<string> {
    const keys = new Set<string>();
    for (let i = 0; i < bc.N; i++)
        for (let j = i + 1; j < bc.N; j++)
            if (bc.adj[i][j]) keys.add(edgeKey(origIndex[i], origIndex[j]));
    return keys;
}

// The full, entirely unrestricted N-ary product - 'all', and 'inter' with zero operands (the usual
// absorbing-element identity for an empty intersection fold, matching Selector's own `(inter)`),
// both denote this. Folding product() across every factor UNCHANGED already produces local indices
// identical to the full flat index space (see combineRestrictedFactor's own doc comment on why an
// unrestricted factor's own "survivors" is the identity map), so origIndex here is simply
// `[0, 1, ..., fpi.total - 1]` - no remapping needed at all.
function fullProductResult(boards: BoardConfig[], fpi: FullProductIndex): { bc: BoardConfig; origIndex: number[] } {
    const bc = boards.reduce((acc, b) => product(acc, b));
    const origIndex = Array.from({ length: fpi.total }, (_, i) => i);
    return { bc, origIndex };
}

// Builds a real BoardConfig directly from an explicit node set AND edge set (both in ORIGINAL
// flat-index terms) - unlike the old buildFromOriginalIndices (see this section's own git history),
// this never re-derives adjacency from `boards[k]`'s own unrestricted adjacency; `edgeKeys` is
// already the complete, authoritative edge list, computed by whichever combinator called this from
// its own operands' own `originalEdgeKeysOf`. Every edge's own two endpoints are guaranteed to
// already be in `keptOriginal` (each combinator below only ever adds an edge alongside both its
// endpoints - see 'union'/'inter'/'diff' below), so no defensive lookup-miss handling is needed here.
// Embedding positions are unaffected by any of this - always the per-board position at the surviving
// tuple's own per-board node index, same as ever.
function buildFromNodesAndEdges(
    boards: BoardConfig[], fpi: FullProductIndex, keptOriginal: Set<number>, edgeKeys: Set<string>,
): { bc: BoardConfig; origIndex: number[] } {
    const origIndex = [...keptOriginal].sort((a, b) => a - b);
    const tuples = origIndex.map(idx => tupleOfFullIndex(fpi, idx));
    const embDim = boards.reduce((s, b) => s + b.emb.embDim, 0);
    const pos = tuples.map(tuple => tuple.flatMap((n, k) => boards[k].emb.pos[n]));
    const K = origIndex.length;
    const localIndexOfOriginal = new Map<number, number>(origIndex.map((orig, i) => [orig, i]));
    const adj = zeroAdj(K);
    for (const key of edgeKeys) {
        const [aStr, bStr] = key.split(',');
        const a = localIndexOfOriginal.get(Number(aStr))!;
        const b = localIndexOfOriginal.get(Number(bStr))!;
        adj[a][b] = 1;
        adj[b][a] = 1;
    }
    return { bc: make(new Embedding(embDim, pos), adj), origIndex };
}

/**
 * Evaluates a ProdSelector against `boards`/`fpi` into a real BoardConfig plus origIndex - every
 * combinator ultimately reduces to a pair of set operations, one over NODES (origIndex, "which of
 * the full product's original flat indices survive" - see FullProductIndex's own doc comment on why
 * that has to be fixed up front, from `boards`' own unrestricted sizes, rather than derived along
 * the way) and one over EDGES (edgeKey pairs, kept ENTIRELY separate from node survival - this is
 * what lets a selector that deliberately excludes an edge between two otherwise-surviving nodes
 * (psBaseNE's own `edgeSel`, or an edge-typed psBase) stay excluded once combined with another
 * selector, rather than being silently reinstated from `boards[k]`'s own unrestricted adjacency).
 *
 * 'all' is the full, unrestricted product (fullProductResult) - trivially both node- and
 * edge-complete, no restriction to speak of.
 *
 * 'base'/'baseNE' both restrict boards[number] (see restrictBoardBySelector/
 * restrictBoardByNodeAndEdgeSelector - the only difference between the two cases) and then, via the
 * shared combineRestrictedFactor, fold the real product() pairwise, left to right, across every
 * factor (boards[number] replaced by its restriction) - mathematically identical adjacency/embedding
 * to a direct N-ary construction, since product()'s own row-major node indexing composes correctly
 * under folding (`product(product(A,B),C)`'s own index `(a*NB+b)*NC+c` already equals the direct
 * 3-ary flattening `a*NB*NC+b*NC+c`). The resulting local node indices (and, since this is a real
 * product() fold rather than a re-derivation, the resulting EDGES too, already correctly reflecting
 * whichever edges the restriction dropped) are then translated back into the fixed full-product
 * index space one at a time (decompose via the RESTRICTED factors' own sizes, substitute the
 * restricted coordinate's own local index for its ORIGINAL boards[number] index via `survivors`,
 * then flatten via `fpi`).
 *
 * 'union'/'inter'/'diff' recursively evaluate their own operands first, read each operand's own
 * node AND edge sets (origIndex, originalEdgeKeysOf(bc, origIndex)) - NOT `boards[k]`'s own
 * unrestricted adjacency - and combine both via the SAME ordinary Set operation the combinator's own
 * name implies: 'union' unions both; 'inter' intersects both (an edge survives only if literally
 * every operand's own edge set contains it, which - since an edge's presence in an operand already
 * implies both its endpoints are in that SAME operand's own node set - automatically guarantees both
 * endpoints survive the node intersection too, no extra filtering needed); 'diff' subtracts `b`'s
 * own NODES from `a`'s (exactly as before - `b` only ever determines node removal, never touches
 * `a`'s own edge exclusions directly), then keeps exactly `a`'s own edges whose both endpoints
 * survived that node removal. Every combined result is finally materialized via
 * buildFromNodesAndEdges - a fresh BoardConfig for exactly the combined node AND edge sets, no
 * re-derivation from the original per-factor boards anywhere in this path.
 */
// Shared by evalProdSelector's own 'base'/'baseNE' cases - see evalProdSelector's own doc comment
// for the full algorithm this implements (folding product() across every factor, `number`'s own
// replaced by `restricted`, then translating the fold's local node indices back into the fixed
// full-product index space via `survivors`/`fpi`). The two cases differ only in how `restricted`/
// `survivors` themselves get computed (restrictBoardBySelector vs.
// restrictBoardByNodeAndEdgeSelector) - everything downstream of that is identical, hence this one
// shared helper rather than two near-duplicate case bodies.
function combineRestrictedFactor(
    boards: BoardConfig[], fpi: FullProductIndex, number: number, restricted: BoardConfig, survivors: number[],
): { bc: BoardConfig; origIndex: number[] } {
    const factorBoards = boards.map((b, i) => i === number ? restricted : b);
    const bc = factorBoards.reduce((acc, b) => product(acc, b));
    const localNs = factorBoards.map(b => b.N);
    const localStride = new Array<number>(localNs.length);
    localStride[localNs.length - 1] = 1;
    for (let k = localNs.length - 2; k >= 0; k--) localStride[k] = localStride[k + 1] * localNs[k + 1];
    const origIndex = new Array<number>(bc.N);
    for (let local = 0; local < bc.N; local++) {
        const tuple = localNs.map((n, k) => Math.floor(local / localStride[k]) % n);
        tuple[number] = survivors[tuple[number]];
        origIndex[local] = fullIndexOf(fpi, tuple);
    }
    return { bc, origIndex };
}

function evalProdSelector(
    boards: BoardConfig[], fpi: FullProductIndex, psel: ProdSelector, random: ClegRandom,
): { bc: BoardConfig; origIndex: number[] } {
    switch (psel.op) {
        case 'all':
            return fullProductResult(boards, fpi);
        case 'base': {
            const { bc: restricted, survivors } = restrictBoardBySelector(boards[psel.number], psel.sel, random);
            return combineRestrictedFactor(boards, fpi, psel.number, restricted, survivors);
        }
        case 'baseNE': {
            const { bc: restricted, survivors } =
                restrictBoardByNodeAndEdgeSelector(boards[psel.number], psel.nodeSel, psel.edgeSel, random);
            return combineRestrictedFactor(boards, fpi, psel.number, restricted, survivors);
        }
        case 'union': {
            const nodes = new Set<number>();
            const edges = new Set<string>();
            for (const item of psel.items) {
                const r = evalProdSelector(boards, fpi, item, random);
                for (const idx of r.origIndex) nodes.add(idx);
                for (const key of originalEdgeKeysOf(r.bc, r.origIndex)) edges.add(key);
            }
            return buildFromNodesAndEdges(boards, fpi, nodes, edges);
        }
        case 'inter': {
            if (psel.items.length === 0) return fullProductResult(boards, fpi);
            const results = psel.items.map(item => evalProdSelector(boards, fpi, item, random));
            let nodes = new Set(results[0].origIndex);
            let edges = originalEdgeKeysOf(results[0].bc, results[0].origIndex);
            for (let i = 1; i < results.length; i++) {
                const nextNodes = new Set(results[i].origIndex);
                nodes = new Set([...nodes].filter(idx => nextNodes.has(idx)));
                const nextEdges = originalEdgeKeysOf(results[i].bc, results[i].origIndex);
                edges = new Set([...edges].filter(key => nextEdges.has(key)));
            }
            return buildFromNodesAndEdges(boards, fpi, nodes, edges);
        }
        case 'diff': {
            const ra = evalProdSelector(boards, fpi, psel.a, random);
            const rb = evalProdSelector(boards, fpi, psel.b, random);
            const bNodes = new Set(rb.origIndex);
            const nodes = new Set([...ra.origIndex].filter(idx => !bNodes.has(idx)));
            const aEdges = originalEdgeKeysOf(ra.bc, ra.origIndex);
            const edges = new Set([...aEdges].filter(key => {
                const [aStr, bStr] = key.split(',');
                return nodes.has(Number(aStr)) && nodes.has(Number(bStr));
            }));
            return buildFromNodesAndEdges(boards, fpi, nodes, edges);
        }
    }
}

// `multiProd(boards, psel)`: the N-ary Cartesian product of `boards` (an egr[]), restricted to
// exactly the subgraph `psel` denotes - see evalProdSelector's own doc comment for the full
// algorithm. `boards` must be non-empty - an N-ary product of zero factors has no principled
// definition here.
BUILTIN_FUNCTIONS['multiProd'] = {
    checkCall: fixedSignature([{ kind: 'array', elem: EGR_TYPE }, PSEL_TYPE], EGR_TYPE),
    call: ([boardsVal, pselVal], { random }) => {
        const boards = (boardsVal as { value: ClegValue[] }).value.map(v => (v as { value: BoardConfig }).value);
        if (boards.length === 0) throw new Error(`cleg: multiProd: boards must be non-empty`);
        const fpi = makeFullProductIndex(boards);
        const psel = (pselVal as { value: ProdSelector }).value;
        return { kind: 'egr', value: evalProdSelector(boards, fpi, psel, random).bc };
    },
};

const HCUBLAT_BOUNDS_TYPE: ClegType = { kind: 'array', elem: { kind: 'array', elem: NUMBER_TYPE } };
const HCUBLAT_POINT_TYPE: ClegType = { kind: 'array', elem: NUMBER_TYPE };
const HCUBLAT_COND_TYPE: ClegType = { kind: 'func', params: [HCUBLAT_POINT_TYPE], returnType: { kind: 'bool' } };
const HCUBLAT_ECOND_TYPE: ClegType =
    { kind: 'func', params: [HCUBLAT_POINT_TYPE, HCUBLAT_POINT_TYPE], returnType: { kind: 'bool' } };
// `adjFn`'s own type (buildSubHcublatCustomAdj below): one point in, the list of OTHER points (as
// their own absolute coordinates) it should connect to, out.
const HCUBLAT_ADJFN_TYPE: ClegType =
    { kind: 'func', params: [HCUBLAT_POINT_TYPE], returnType: { kind: 'array', elem: HCUBLAT_POINT_TYPE } };

// Parses/validates `boundsVal` into per-dimension `lo`/`dims` - shared by every subHcublatB
// overload's own construction function (buildSubHcublat/buildSubHcublatCustomAdj below), since this
// part of the semantics (see buildSubHcublat's own doc comment on the exact rounding rule) is
// identical between them; everything downstream of this - how nodes survive, how edges form - is
// not, which is why the two don't share a single combined construction function.
function parseHcublatBounds(boundsVal: ClegValue): { lo: number[]; dims: number[] } {
    const boundsArr = (boundsVal as { value: ClegValue[] }).value;
    const k = boundsArr.length;
    if (k === 0) throw new Error(`cleg: 'subHcublatB' bounds must be non-empty`);
    const lo = new Array<number>(k);
    const dims = new Array<number>(k);
    boundsArr.forEach((pairVal, i) => {
        const pair = (pairVal as { value: ClegValue[] }).value;
        if (pair.length !== 2)
            throw new Error(`cleg: 'subHcublatB' bounds[${i}] must have exactly 2 entries (lower, upper), got ${pair.length}`);
        // `lo`/`hi` need not themselves be integers - rounded to the nearest integer lattice
        // point INWARD (lo up, hi down) before use, so e.g. `[0.5, 2.5]` becomes the integer
        // range `[1, 2]`, not an error.
        const a = Math.ceil((pair[0] as { value: number }).value);
        const b = Math.floor((pair[1] as { value: number }).value);
        if (a > b)
            throw new Error(
                `cleg: 'subHcublatB' bounds[${i}] has no integer lattice point in range after ` +
                `rounding (lower up, upper down), got [${a}, ${b}]`);
        lo[i] = a;
        dims[i] = b - a + 1;
    });
    return { lo, dims };
}

// Full-lattice flat index -> per-dimension local coordinates (0..dims[i]-1) - shared by
// buildSubHcublat/buildSubHcublatCustomAdj's own point-enumeration loops below.
function coordsFromFlatIndex(n: number, dims: number[]): number[] {
    const coords = new Array<number>(dims.length);
    for (let i = 0; i < dims.length; i++) { coords[i] = n % dims[i]; n = Math.floor(n / dims[i]); }
    return coords;
}

// Recenters `pos` in place, per dimension, so its own bounding box (over exactly the surviving
// nodes, NOT `bounds` itself) is centered at the origin - shared by buildSubHcublat/
// buildSubHcublatCustomAdj's own final step, since `cond`/`adjFn` may keep a shape nowhere near
// centered within the hyperrectangle they were given. No-op when `pos` is empty.
function recenterPositions(pos: number[][], k: number): void {
    const N = pos.length;
    if (N === 0) return;
    const mid = new Array<number>(k);
    for (let i = 0; i < k; i++) {
        let minC = pos[0][i];
        let maxC = pos[0][i];
        for (let j = 1; j < N; j++) {
            if (pos[j][i] < minC) minC = pos[j][i];
            if (pos[j][i] > maxC) maxC = pos[j][i];
        }
        mid[i] = (minC + maxC) / 2;
    }
    for (const p of pos) for (let i = 0; i < k; i++) p[i] -= mid[i];
}

// The general construction shared by `subHcublatB(bounds, cond)`/`subHcublatB(bounds, cond, econd)`
// - a "sub-region" of an N-dimensional hypercubical lattice. `bounds` (see parseHcublatBounds
// above) describes the bounding hyperrectangle; `cond` decides which lattice points inside it
// actually become nodes, called once per candidate point (as that point's own N coordinates, a
// `number[]`) via callUserFunction - the reason `funcs` is threaded through BuiltinFunction's own
// `call` signature in the first place. `econd` gates which of the resulting structural grid edges
// (connecting points whose coordinates differ by exactly 1 in exactly one dimension) actually get
// added - called once per structural edge CANDIDATE between two surviving points, as their own two
// N-dim coordinate arrays (lower-coordinate point first, a canonical order so the result is a valid
// symmetric adjacency regardless of whether `econd` itself is symmetric). Surviving nodes keep
// their own lattice coordinates, re-centered (see below), as their N-dim embedding position - same
// convention, and the same full-lattice-index/stride bookkeeping to avoid an O(survivors^2)
// adjacency scan, as shared/boardConfig.ts's own hypercuboidBoard, just over an explicit
// per-dimension [lo, hi] rather than always starting at 0 - unlike hypercuboidBoard, the
// re-centering (see the end of this function) is computed from the SURVIVING nodes' own bounding
// box, not from `bounds` itself, since `cond` may keep a shape nowhere near centered within the
// hyperrectangle it was given.
function buildSubHcublat(
    boundsVal: ClegValue, condVal: ClegValue, econd: (a: number[], b: number[]) => boolean, globals: GlobalInfo,
): ClegValue {
    const { lo, dims } = parseHcublatBounds(boundsVal);
    const k = lo.length;
    // `condVal` may be a plain top-level-function reference OR a partial application (e.g.
    // `goDeskCond(l, w, h, fw, fh, in, #)`) closing over everything but the one open `number[]`
    // position - fillHoles interleaves `pointArg` into whichever slot that is, rather than
    // assuming `fn`'s own full parameter list is just `[pointArg]` (it was, for a plain
    // reference, but not in general once `cond` can be a closure).
    const cond = condVal as { name: string; boundArgs: (ClegValue | null)[] };
    const fn = globals.funcs[cond.name];

    const strides = new Array<number>(k);
    strides[0] = 1;
    for (let i = 1; i < k; i++) strides[i] = strides[i - 1] * dims[i - 1];
    const fullN = dims.reduce((p, d) => p * d, 1);

    // Only surviving (cond-kept) nodes get a board index (compacted, in ascending
    // full-lattice-index order) - boardIdxOf maps a full-lattice index to that compacted index,
    // absent for a point cond rejected.
    const boardIdxOf = new Map<number, number>();
    const survivingLocal: number[][] = [];
    const pos: number[][] = [];
    for (let n = 0; n < fullN; n++) {
        const local = coordsFromFlatIndex(n, dims);
        const point = local.map((c, i) => c + lo[i]);
        const pointArg: ClegValue = {
            kind: 'array', elem: NUMBER_TYPE, value: point.map(v => ({ kind: 'number', value: v })),
        };
        const keep = (callUserFunction(fn, fillHoles(cond.boundArgs, [pointArg]), globals) as { value: boolean }).value;
        if (!keep) continue;
        boardIdxOf.set(n, survivingLocal.length);
        survivingLocal.push(local);
        pos.push(point);
    }
    const N = survivingLocal.length;

    // Only the delta=+1 direction is scanned (rather than both +1/-1, as a "does A have neighbor B"
    // check alone would need) - each structural edge is a candidate exactly once this way, in a
    // canonical (lower-coordinate-first) order, with `econd`'s own verdict mirrored into both
    // adjacency cells.
    const adj = zeroAdj(N);
    for (let bi = 0; bi < N; bi++) {
        const local = survivingLocal[bi];
        for (let i = 0; i < k; i++) {
            const nc = local[i] + 1;
            if (nc >= dims[i]) continue;
            const nlocal = local.slice();
            nlocal[i] = nc;
            const flat = nlocal.reduce((s, c, j) => s + c * strides[j], 0);
            const nbi = boardIdxOf.get(flat);
            if (nbi === undefined) continue;
            if (!econd(pos[bi], pos[nbi])) continue;
            adj[bi][nbi] = 1;
            adj[nbi][bi] = 1;
        }
    }

    recenterPositions(pos, k);
    return { kind: 'egr', value: make(new Embedding(k, pos), adj) };
}

// Builds a plain JS `(a, b) => boolean` callback out of a cleg `func`-typed `econdVal`, evaluated
// the same way buildSubHcublat's own `cond` already is (callUserFunction/fillHoles, since it may be
// a partial application) - shared by subHcublatB's econd overload only; the plain 2-arg overload
// never calls this, passing a trivial `() => true` (every structural edge kept) straight to
// buildSubHcublat instead.
function econdCallback(econdVal: ClegValue, globals: GlobalInfo): (a: number[], b: number[]) => boolean {
    const econd = econdVal as { name: string; boundArgs: (ClegValue | null)[] };
    const fn = globals.funcs[econd.name];
    return (a, b) => {
        const aArg: ClegValue = { kind: 'array', elem: NUMBER_TYPE, value: a.map(v => ({ kind: 'number', value: v })) };
        const bArg: ClegValue = { kind: 'array', elem: NUMBER_TYPE, value: b.map(v => ({ kind: 'number', value: v })) };
        return (callUserFunction(fn, fillHoles(econd.boundArgs, [aArg, bArg]), globals) as { value: boolean }).value;
    };
}

// The construction behind `subHcublatB`'s third, `adjFn` overload - deliberately a SEPARATE
// function from buildSubHcublat above, not another parameter threaded into it, because it discards
// that function's whole structural-edge notion rather than merely gating it: `cond` still decides
// which lattice points become nodes (via parseHcublatBounds + callUserFunction, same as
// buildSubHcublat's own), but adjacency comes ENTIRELY from `adjFn` - the cubical lattice's own
// "differs by 1 in one dimension" structure plays no role in which edges exist. `adjFn(point)`
// names, for one surviving node, the exact list of OTHER points (as their own absolute
// coordinates) it should connect to; each is looked up directly by coordinate (not by full-lattice
// index/stride, since a named target may be anywhere, not just adjacent in the structural sense) -
// a target that doesn't match any surviving node (out of `bounds`, cond-rejected, non-integer, or
// simply not a real point) is silently skipped, and naming a node's own coordinates back is
// silently ignored too (no self-loops). Every edge `adjFn` names is added as undirected (mirrored
// into both adjacency cells) regardless of whether the target's own adjFn(...) call names it back -
// the caller only has to decide once, from either endpoint. Re-centering matches buildSubHcublat's
// own (see its doc comment).
function buildSubHcublatCustomAdj(
    boundsVal: ClegValue, condVal: ClegValue, adjFn: (point: number[]) => number[][], globals: GlobalInfo,
): ClegValue {
    const { lo, dims } = parseHcublatBounds(boundsVal);
    const k = lo.length;
    const cond = condVal as { name: string; boundArgs: (ClegValue | null)[] };
    const fn = globals.funcs[cond.name];

    const fullN = dims.reduce((p, d) => p * d, 1);

    // Surviving nodes, keyed by their own absolute coordinates (joined into a string) rather than
    // by full-lattice index - `adjFn` names neighbors by coordinate, which (unlike a structural
    // edge candidate) may fall anywhere, not just at a fixed stride offset from the current point.
    const boardIdxOfPoint = new Map<string, number>();
    const pos: number[][] = [];
    for (let n = 0; n < fullN; n++) {
        const local = coordsFromFlatIndex(n, dims);
        const point = local.map((c, i) => c + lo[i]);
        const pointArg: ClegValue = {
            kind: 'array', elem: NUMBER_TYPE, value: point.map(v => ({ kind: 'number', value: v })),
        };
        const keep = (callUserFunction(fn, fillHoles(cond.boundArgs, [pointArg]), globals) as { value: boolean }).value;
        if (!keep) continue;
        boardIdxOfPoint.set(point.join(','), pos.length);
        pos.push(point);
    }
    const N = pos.length;

    const adj = zeroAdj(N);
    for (let bi = 0; bi < N; bi++) {
        for (const target of adjFn(pos[bi])) {
            const nbi = boardIdxOfPoint.get(target.join(','));
            if (nbi === undefined || nbi === bi) continue;
            adj[bi][nbi] = 1;
            adj[nbi][bi] = 1;
        }
    }

    recenterPositions(pos, k);
    return { kind: 'egr', value: make(new Embedding(k, pos), adj) };
}

// Builds a plain JS `(point) => number[][]` callback out of a cleg `func`-typed `adjFnVal` -
// evaluated the same closure-aware way econdCallback's own is, but converts its return VALUE (a
// cleg `number[][]`) back into a plain nested array rather than just unwrapping a `bool`. Shared by
// subHcublatB's adjFn overload only.
function adjFnCallback(adjFnVal: ClegValue, globals: GlobalInfo): (point: number[]) => number[][] {
    const adjFn = adjFnVal as { name: string; boundArgs: (ClegValue | null)[] };
    const fn = globals.funcs[adjFn.name];
    return (point) => {
        const pointArg: ClegValue = {
            kind: 'array', elem: NUMBER_TYPE, value: point.map(v => ({ kind: 'number', value: v })),
        };
        const result = callUserFunction(fn, fillHoles(adjFn.boundArgs, [pointArg]), globals) as { value: ClegValue[] };
        return result.value.map(inner =>
            (inner as { value: ClegValue[] }).value.map(v => (v as { value: number }).value));
    };
}

// `subHcublatB(bounds, cond)` / `subHcublatB(bounds, cond, econd)` / `subHcublatB(bounds, cond,
// adjFn)`: the first two build via buildSubHcublat (the 2-arg overload with a trivial econd, i.e.
// unchanged behavior from before econd existed; the econd overload with a real one, econdCallback
// above), the third via the wholly separate buildSubHcublatCustomAdj (adjFnCallback above) - see
// its own doc comment for why it isn't just a third mode of buildSubHcublat. The 3rd argument's own
// arity (1 param vs. 2) is what checkCall/call both use to tell the econd/adjFn overloads apart -
// their return types differ too (bool vs. number[][]), but arity alone is already unambiguous.
function subHcublatCheckCall(callee: string, argTypes: ClegType[]): ClegType {
    if (argTypes.length !== 2 && argTypes.length !== 3)
        throw new Error(`cleg: '${callee}' expects 2 or 3 argument(s), got ${argTypes.length}`);
    if (!typeEquals(argTypes[0], HCUBLAT_BOUNDS_TYPE))
        throw new Error(`cleg: '${callee}' argument 1: expected ${typeToString(HCUBLAT_BOUNDS_TYPE)}, got ${typeToString(argTypes[0])}`);
    if (!typeEquals(argTypes[1], HCUBLAT_COND_TYPE))
        throw new Error(`cleg: '${callee}' argument 2: expected ${typeToString(HCUBLAT_COND_TYPE)}, got ${typeToString(argTypes[1])}`);
    if (argTypes.length === 3 && !typeEquals(argTypes[2], HCUBLAT_ECOND_TYPE) && !typeEquals(argTypes[2], HCUBLAT_ADJFN_TYPE))
        throw new Error(
            `cleg: '${callee}' argument 3: expected ${typeToString(HCUBLAT_ECOND_TYPE)} or ` +
            `${typeToString(HCUBLAT_ADJFN_TYPE)}, got ${typeToString(argTypes[2])}`);
    return EGR_TYPE;
}
BUILTIN_FUNCTIONS['subHcublatB'] = {
    checkCall: subHcublatCheckCall,
    call([boundsVal, condVal, thirdVal], globals) {
        if (!thirdVal) return buildSubHcublat(boundsVal, condVal, () => true, globals);
        const third = thirdVal as { params: ClegType[] };
        if (third.params.length === 2) return buildSubHcublat(boundsVal, condVal, econdCallback(thirdVal, globals), globals);
        return buildSubHcublatCustomAdj(boundsVal, condVal, adjFnCallback(thirdVal, globals), globals);
    },
};

// ── Evaluation ───────────────────────────────────────────────────────────────

interface ValueEnv { vars: Map<string, ClegValue>; parent: ValueEnv | null; }
// Mirrors shared/clegCheck.ts's own lookupVarType `| undefined` convention - evalExpr's own
// Identifier/CallExpr cases need to tell "not a local variable" apart from "found" (falling back to
// a top-level function reference/call in the former case), unlike lookupValue/setValue below, which
// are always used where typecheckCleg already guarantees the variable exists.
function lookupValueOptional(env: ValueEnv, name: string): ClegValue | undefined {
    for (let e: ValueEnv | null = env; e; e = e.parent) { const v = e.vars.get(name); if (v) return v; }
    return undefined;
}
function lookupValue(env: ValueEnv, name: string): ClegValue {
    const v = lookupValueOptional(env, name);
    // Unreachable in a program that has passed typecheckCleg - every Identifier/AssignStmt there
    // already resolved to a declared variable.
    if (!v) throw new Error(`cleg: undeclared variable '${name}'`);
    return v;
}

/** Mutates `name`'s existing binding in place, in whichever env of the chain declared it - unlike
 * VarDecl's own `env.vars.set` (which always creates a fresh binding in the innermost scope), this
 * walks up to the declaring scope first so an assignment inside a nested block/if-branch is visible
 * to the enclosing scope that declared the variable, not just shadowed locally. */
function setValue(env: ValueEnv, name: string, value: ClegValue): void {
    for (let e: ValueEnv | null = env; e; e = e.parent) {
        if (e.vars.has(name)) { e.vars.set(name, value); return; }
    }
    // Unreachable in a program that has passed typecheckCleg - see lookupValue above.
    throw new Error(`cleg: undeclared variable '${name}'`);
}

/** Deep-clones an array value's own array structure (recursively, for a nested `T[][]`) so indexed
 * mutation (`arr[i] = x;`, see evalStmt's own AssignStmt case) can never be observed through another
 * variable that was previously assigned `= arr` or received it as a function argument - this
 * language's arrays are value types, not shared references (see shared/clegBase.ts's own top
 * comment). Every other ClegValue kind either can't be mutated in place at all, or (an array ELEMENT
 * that isn't itself an array - a number/egr/sel/set/... ) can only ever be wholesale REPLACED via an
 * indexed assignment, never mutated internally - so only the array *structure* itself needs a fresh
 * copy, not every value reachable from it; called at every site a value is bound to a (potentially
 * long-lived, aliasable) variable - VarDecl's init, a whole-value AssignStmt, and a function
 * argument's own param binding - a no-op passthrough for anything that isn't (or doesn't contain) an
 * array. */
function cloneArrayValue(v: ClegValue): ClegValue {
    if (v.kind !== 'array') return v;
    return { kind: 'array', elem: v.elem, value: v.value.map(cloneArrayValue) };
}

/** Validates that `idx` is a usable index into an array of `length` elements, returning it - shared
 * by evalExpr's own IndexExpr (read) case and evalStmt's own indexed AssignStmt (write) case, so
 * both report an out-of-bounds index the same way. */
function validateArrayIndex(idx: number, length: number): number {
    if (!Number.isInteger(idx) || idx < 0 || idx >= length)
        throw new Error(`cleg: array index ${idx} out of bounds for array of length ${length}`);
    return idx;
}

/** Interleaves `suppliedArgs` (in order) into `boundArgs`' own `null` ("still uninstantiated")
 * slots, producing the full argument list the original function actually needs - used by evalExpr's
 * own CallExpr case whenever it calls through a `func` value, whether that value is a plain
 * function-pointer reference (every slot `null`, so this is just `suppliedArgs` unchanged) or a
 * partial application (see ClegValue's own 'func' doc comment) - one shared interleaving rule for
 * both, rather than treating them as two different cases. */
function fillHoles(boundArgs: (ClegValue | null)[], suppliedArgs: ClegValue[]): ClegValue[] {
    let i = 0;
    return boundArgs.map(b => (b === null ? suppliedArgs[i++] : b));
}

/** Merges a partial-application CallExpr's own `args` (at least one is a HoleExpr) into `boundArgs`'
 * own currently-open (`null`) slots, in order - evaluating each non-hole argument now (once,
 * eagerly) and leaving each hole slot open, producing the NEW boundArgs for the resulting (possibly
 * still-partial) closure. Mirrors shared/clegCheck.ts's own checkPartialApplication "same merge
 * either way" reasoning: starting from a fresh all-`null` boundArgs (a bare top-level function name,
 * nothing bound yet) or an existing value's own boundArgs (a plain pointer, still all-`null`, or an
 * already-partial closure) is the exact same operation, just a different starting point. */
function mergeBoundArgs(boundArgs: (ClegValue | null)[], args: Expr[], env: ValueEnv, globals: GlobalInfo): (ClegValue | null)[] {
    let j = 0;
    return boundArgs.map(b => {
        if (b !== null) return b;
        const a = args[j++];
        return a.kind === 'HoleExpr' ? null : cloneArrayValue(evalExpr(a, env, globals));
    });
}

type UserFuncTable = Record<string, FunctionDecl>;

// Per-run state every evaluation function threads through alongside its ValueEnv - the program's
// own top-level functions, and the random generator every random selector/builtin/board modifier
// draws from (one per run, so a run's draws depend only on its own seed).
interface GlobalInfo {
    funcs: UserFuncTable;
    random: ClegRandom;
}

// Thrown to unwind out of nested blocks/if-statements on `return` - always caught by
// callUserFunction below, never escapes runCleg itself.
class ReturnSignal { constructor(public value: ClegValue) {} }
// Thrown by BreakStmt/ContinueStmt to unwind out of nested blocks/if-statements up to the innermost
// enclosing ForStmt/WhileStmt's own try/catch (see evalStmt's own ForStmt/WhileStmt cases) - never
// escapes past there in a program that has passed typecheckCleg (checkStmt's own `inLoop` check
// already rejected either one outside a loop). A ReturnSignal thrown from inside a loop body is
// neither of these, so it passes straight through both catches unchanged, all the way up to
// callUserFunction, exactly as if the loop weren't there.
class BreakSignal {}
class ContinueSignal {}

function evalBlock(block: Block, parent: ValueEnv, globals: GlobalInfo): void {
    const env: ValueEnv = { vars: new Map(), parent };
    for (const stmt of block.stmts) evalStmt(stmt, env, globals);
}

function evalStmt(stmt: Stmt, env: ValueEnv, globals: GlobalInfo): void {
    switch (stmt.kind) {
        case 'VarDecl':
            env.vars.set(stmt.name, cloneArrayValue(evalExpr(stmt.init, env, globals)));
            return;
        case 'AssignStmt': {
            const value = cloneArrayValue(evalExpr(stmt.value, env, globals));
            if (stmt.indices.length === 0) {
                setValue(env, stmt.name, value);
                return;
            }
            // Walk down into the array named `stmt.name`, following every index but the last (each
            // of which - checkStmt's own AssignStmt case already guarantees - lands on another
            // array), then mutate the final slot in place. `target` is the SAME object stored in
            // `env` (lookupValue never copies), which is safe to mutate directly precisely because
            // cloneArrayValue already guarantees nothing else aliases it (see that function's own
            // doc comment).
            let target = lookupValue(env, stmt.name) as { kind: 'array'; value: ClegValue[] };
            for (let i = 0; i < stmt.indices.length - 1; i++) {
                const idxValue = (evalExpr(stmt.indices[i], env, globals) as { kind: 'number'; value: number }).value;
                const idx = validateArrayIndex(idxValue, target.value.length);
                target = target.value[idx] as { kind: 'array'; value: ClegValue[] };
            }
            const lastIdxValue =
                (evalExpr(stmt.indices[stmt.indices.length - 1], env, globals) as { kind: 'number'; value: number }).value;
            const lastIdx = validateArrayIndex(lastIdxValue, target.value.length);
            target.value[lastIdx] = value;
            return;
        }
        case 'IfStmt': {
            const cond = evalExpr(stmt.cond, env, globals) as { kind: 'bool'; value: boolean };
            if (cond.value) evalBlock(stmt.then, env, globals);
            else if (stmt.else_) stmt.else_.kind === 'Block' ? evalBlock(stmt.else_, env, globals) : evalStmt(stmt.else_, env, globals);
            return;
        }
        case 'ForStmt': {
            // One scope for the whole loop (init's own variable, if any, persists across every
            // iteration) - body gets its own further-nested scope each iteration via evalBlock,
            // same as any other BLOCK - see ForStmt's own doc comment. The try/catch around
            // evalBlock is BreakStmt/ContinueStmt's own unwind target (see BreakSignal/
            // ContinueSignal's own doc comment) - `continue` still runs `update` below before the
            // next `cond` check, exactly like real C++; `break` skips straight past the loop
            // entirely, never running `update` again.
            const loopEnv: ValueEnv = { vars: new Map(), parent: env };
            if (stmt.init) evalStmt(stmt.init, loopEnv, globals);
            while (!stmt.cond || (evalExpr(stmt.cond, loopEnv, globals) as { kind: 'bool'; value: boolean }).value) {
                try {
                    evalBlock(stmt.body, loopEnv, globals);
                } catch (e) {
                    if (e instanceof BreakSignal) break;
                    if (!(e instanceof ContinueSignal)) throw e;
                }
                if (stmt.update) evalStmt(stmt.update, loopEnv, globals);
            }
            return;
        }
        case 'WhileStmt': {
            // Same BreakStmt/ContinueStmt unwind target as ForStmt above - see its own comment.
            while ((evalExpr(stmt.cond, env, globals) as { kind: 'bool'; value: boolean }).value) {
                try {
                    evalBlock(stmt.body, env, globals);
                } catch (e) {
                    if (e instanceof BreakSignal) break;
                    if (!(e instanceof ContinueSignal)) throw e;
                }
            }
            return;
        }
        case 'BreakStmt':
            throw new BreakSignal();
        case 'ContinueStmt':
            throw new ContinueSignal();
        case 'ReturnStmt':
            throw new ReturnSignal(evalExpr(stmt.value, env, globals));
        case 'ExprStmt':
            evalExpr(stmt.expr, env, globals);
            return;
        case 'Block':
            evalBlock(stmt, env, globals);
            return;
    }
}

function evalExpr(expr: Expr, env: ValueEnv, globals: GlobalInfo): ClegValue {
    switch (expr.kind) {
        case 'NumberLit': return { kind: 'number', value: expr.value };
        case 'StringLit': return { kind: 'string', value: expr.value };
        case 'BoolLit': return { kind: 'bool', value: expr.value };
        case 'Identifier': {
            const v = lookupValueOptional(env, expr.name);
            if (v) return v;
            // Not a variable - a bare reference to one of program's own top-level functions, used as
            // a function-pointer value (checkExpr already confirmed this resolves and is func-typed).
            const fn = globals.funcs[expr.name];
            return {
                kind: 'func', params: fn.params.map(p => p.type), returnType: fn.returnType, name: expr.name,
                boundArgs: fn.params.map(() => null),
            };
        }
        case 'ArrayLit': {
            const values = expr.elements.map(e => evalExpr(e, env, globals));
            // typecheckCleg already rejected an empty or mixed-element-type literal, so the first
            // value's own type is always the array's element type.
            return { kind: 'array', elem: clegValueType(values[0]), value: values };
        }
        case 'SetLit': {
            const values = expr.elements.map(e => evalExpr(e, env, globals));
            // typecheckCleg already rejected an empty, mixed-element-type, or non-SET_ELEM_KINDS
            // literal, so the first value's own type is always the set's element type.
            return makeClegSet(clegValueType(values[0]), values);
        }
        case 'CallExpr': {
            if (expr.args.some(a => a.kind === 'HoleExpr')) {
                // Partial application - checkExpr already confirmed expr.callee names either a
                // top-level function or a local func-typed variable (never a builtin) whenever any
                // arg is '#'. mergeBoundArgs evaluates each non-hole argument now (once, eagerly),
                // exactly like an ordinary call's own arguments - cloneArrayValue matters here for
                // the same reason it does at any other site a value is bound into a (potentially
                // long-lived) slot: `boundArgs` itself, held inside the resulting closure, is exactly
                // such a slot. Starting from a variable's own boundArgs (rather than a fresh all-null
                // one) is what lets this further-apply an already-partial closure.
                const varValue = lookupValueOptional(env, expr.callee);
                const fv = varValue as { kind: 'func'; name: string; boundArgs: (ClegValue | null)[] } | undefined;
                const name = fv ? fv.name : expr.callee;
                const fn = globals.funcs[name];
                const startingBoundArgs = fv ? fv.boundArgs : fn.params.map(() => null);
                const boundArgs = mergeBoundArgs(startingBoundArgs, expr.args, env, globals);
                const holeParams = fn.params.filter((_, i) => boundArgs[i] === null).map(p => p.type);
                return { kind: 'func', params: holeParams, returnType: fn.returnType, name, boundArgs };
            }
            const args = expr.args.map(a => evalExpr(a, env, globals));
            const builtin = BUILTIN_FUNCTIONS[expr.callee];
            if (builtin) return builtin.call(args, globals);
            // A local variable of func type shadows a same-named top-level function - see checkExpr's
            // own CallExpr case, which already required this to resolve the same way. fillHoles
            // handles a plain (never-partially-applied) function value transparently, since its own
            // `boundArgs` is all `null`.
            const varValue = lookupValueOptional(env, expr.callee);
            if (varValue) {
                const fv = varValue as { kind: 'func'; name: string; boundArgs: (ClegValue | null)[] };
                return callUserFunction(globals.funcs[fv.name], fillHoles(fv.boundArgs, args), globals);
            }
            return callUserFunction(globals.funcs[expr.callee], args, globals);
        }
        case 'BinaryExpr': {
            // `&&`/`||` short-circuit here, before ever reaching BINARY_OPERATOR_OVERLOADS below -
            // see BinOp's own doc comment. checkExpr already required both operands to be bool, so
            // the short-circuited result is always just whichever side actually determines it: `&&`
            // returns false without evaluating `right` at all if `left` is already false, otherwise
            // `right`'s own value; `||` is the mirror image.
            if (expr.op === '&&' || expr.op === '||') {
                const l = (evalExpr(expr.left, env, globals) as { kind: 'bool'; value: boolean }).value;
                if (expr.op === '&&') return l ? evalExpr(expr.right, env, globals) : { kind: 'bool', value: false };
                return l ? { kind: 'bool', value: true } : evalExpr(expr.right, env, globals);
            }
            const l = evalExpr(expr.left, env, globals);
            const r = evalExpr(expr.right, env, globals);
            for (const overload of BINARY_OPERATOR_OVERLOADS[expr.op]) {
                const m = overload.match(clegValueType(l), clegValueType(r));
                if (m) return m.eval(l, r);
            }
            // Unreachable in a program that has passed typecheckCleg.
            throw new Error(`cleg: operator '${expr.op}' has no overload for these operand types at runtime`);
        }
        case 'UnaryExpr': {
            if (expr.op === '-') {
                const v = (evalExpr(expr.operand, env, globals) as { kind: 'number'; value: number }).value;
                return { kind: 'number', value: -v };
            }
            const v = (evalExpr(expr.operand, env, globals) as { kind: 'bool'; value: boolean }).value;
            return { kind: 'bool', value: !v };
        }
        case 'NilExpr': return { kind: 'array', elem: expr.type, value: [] };
        case 'IndexExpr': {
            const arr = evalExpr(expr.array, env, globals) as { kind: 'array'; elem: ClegType; value: ClegValue[] };
            const idxValue = (evalExpr(expr.index, env, globals) as { kind: 'number'; value: number }).value;
            const idx = validateArrayIndex(idxValue, arr.value.length);
            return arr.value[idx];
        }
        // Unreachable - CallExpr's own case above always filters HoleExpr args out before recursing
        // into evalExpr for the rest; the parser never produces one anywhere else.
        case 'HoleExpr':
            throw new Error(`cleg: '#' is only valid as an argument in a partial-application call`);
    }
}

function callUserFunction(fn: FunctionDecl, args: ClegValue[], globals: GlobalInfo): ClegValue {
    // cloneArrayValue here (not just at the call site's own VarDecl/AssignStmt) is what makes an
    // array argument a genuine value-copy rather than a reference to the caller's own array, exactly
    // like passing one to another variable - see cloneArrayValue's own doc comment.
    const env: ValueEnv = { vars: new Map(fn.params.map((p, i) => [p.name, cloneArrayValue(args[i])])), parent: null };
    try {
        evalBlock(fn.body, env, globals);
    } catch (e) {
        if (e instanceof ReturnSignal) return e.value;
        throw e;
    }
    throw new Error(`cleg: function '${fn.name}' fell off its own end without a 'return'`);
}

/**
 * Type-checks, then runs an already-parsed `program`: every top-level TopStmt runs in turn, left to
 * right, in one scope shared across all of them (see ClegProgram's own doc comment - entirely
 * separate from any function's own env, so none of this is visible inside a function body) - not
 * just the last one, since an earlier statement can still throw before the last one is ever reached,
 * the usual "run for effect" statement-sequencing semantics. There is no `main` and no other
 * designated entry-point function; the program's own value is whatever its last top-level statement
 * (an ExprStmt - typecheckCleg already required it) evaluated to. Always re-typechecks even if the
 * caller already did (e.g. GameConfig.boardDescr may have been validated once already at edit time,
 * but could also have arrived as untrusted deserialized JSON) - cheap relative to actually
 * evaluating, and a program's `program.functions`/`program.stmts` AST could in principle have been
 * hand-built or tampered with since it was last checked.
 */
export function runClegProgram(program: ClegProgram, seed: number): ClegValue {
    typecheckCleg(program);
    const funcs: UserFuncTable = {};
    for (const fn of program.functions) funcs[fn.name] = fn;
    // Every random builtin (rrmn/randRmN/...) draws from this one generator, so a run is fully
    // determined by (program, seed).
    const globals: GlobalInfo = { funcs, random: new ClegRandom(seed) };

    // One env shared across every top-level TopStmt - see typecheckCleg's own matching env.
    const env: ValueEnv = { vars: new Map(), parent: null };
    let result: ClegValue | undefined;
    for (const stmt of program.stmts) {
        if (stmt.kind === 'ExprStmt') result = evalExpr(stmt.expr, env, globals);
        else evalStmt(stmt, env, globals);
    }
    return result!; // typecheckCleg already required the last top-level statement to be an ExprStmt
}

/** Parses `source`, then runs it via runClegProgram - see that function's own doc comment. */
export function runCleg(source: string, seed: number): ClegValue {
    return runClegProgram(parseCleg(source), seed);
}

/** Type-checks `program` (see typecheckCleg) and additionally requires its own result type to be
 * `egr` - the shape every GameConfig.boardDescr must satisfy. Throws (with a message naming the
 * actual result type) if `program` type-checks but doesn't produce an `egr`. */
export function typecheckClegAsBoard(program: ClegProgram): void {
    const t = typecheckCleg(program);
    if (t.kind !== 'egr') throw new Error(`cleg: a board description must produce an egr, got ${typeToString(t)}`);
}

/**
 * Type-checks `program` as a board description (typecheckClegAsBoard), runs it (runClegProgram),
 * and unwraps the resulting `egr`'s own BoardConfig - the one entry point every GameConfig ->
 * BoardConfig call site (src/renderer.ts, src/main.ts, server/src/onlineGameManager.ts) uses
 * instead of the old boardType/boardArgs + applyModifiers two-step. A game passes its own
 * GameConfig.boardSeed as `seed`, so every participant builds the same board.
 */
export function buildBoardFromCleg(program: ClegProgram, seed: number): BoardConfig {
    typecheckClegAsBoard(program);
    return (runClegProgram(program, seed) as { kind: 'egr'; value: BoardConfig }).value;
}
