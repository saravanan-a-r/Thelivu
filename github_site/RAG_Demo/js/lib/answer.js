// Answer clean-up after decoding, the same rules as adapter/answering_adapter/prep/stage3/postprocess.py:
// a sentence or numbered step that adds no word to an earlier one (and drops at most two of its words) is a
// repeat and is removed, then the steps are renumbered 1, 2, 3, ... Greedy decoding sometimes returns to a step
// it already wrote; a correct answer has no such line and passes through unchanged.

const CITE = /\s*\[\d+\]/g;
const STEP = /^(\d+)\.\s+/;
const SENTENCE = /(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9"'(])/;

const words = (unit) => new Set(unit.replace(STEP, '').replace(CITE, ' ').toLowerCase().match(/[a-z0-9]+/g) ?? []);

function repeats(unit, seen) {
  const t = words(unit);
  if (t.size < 6) return false;
  return seen.some((s) => {
    if (s.size < 6) return false;
    for (const w of t) if (!s.has(w)) return false;
    let dropped = 0;
    for (const w of s) if (!t.has(w)) dropped += 1;
    return dropped <= 2;
  });
}

export function cleanAnswer(text) {
  const seen = [];
  const out = [];
  let step = 0;
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    if (STEP.test(line)) {
      if (repeats(line, seen)) continue;
      seen.push(words(line));
      step += 1;
      out.push(line.replace(STEP, `${step}. `));
      continue;
    }
    const kept = [];
    for (const sentence of line.split(SENTENCE)) {
      if (sentence.trim() && !repeats(sentence, seen)) {
        seen.push(words(sentence));
        kept.push(sentence.trim());
      }
    }
    if (kept.length) out.push(kept.join(' '));
  }
  return out.join('\n');
}
