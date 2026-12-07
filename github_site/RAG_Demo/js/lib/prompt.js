// The answering adapter's input, exactly as adapter/answering_adapter/train.py builds it:
//   <mode> <q> question </q> <c> [1] title: text </c> ... </s>

const ESC = '';
const ESCAPED_SPACE_MARK = '';

/** A literal "▁" would decode as a space, so it is escaped as the training data was. */
export const escapeText = (text) => text.replace(/[▁]/g, (c) => (c === ESC ? ESC + ESC : ESC + ESCAPED_SPACE_MARK));
export const unescapeText = (text) => text.replace(/([])/g, (_, c) => (c === ESC ? ESC : '▁'));

const FRAME = { mode: '<reserved_5>', qOpen: '<reserved_6>', qClose: '<reserved_7>', cOpen: '<reserved_8>', cClose: '<reserved_9>' };

/** Encoder ids, and how many of the passages (best first) fitted in `limit` tokens. */
export function answerInput(tokenizer, question, passages, limit) {
  const frame = Object.fromEntries(Object.entries(FRAME).map(([k, token]) => [k, tokenizer.tokenToId(token)]));
  const eos = tokenizer.tokenToId('</s>');
  const encode = (text) => tokenizer.encode(escapeText(text));
  const ids = [frame.mode, frame.qOpen, ...encode(question), frame.qClose];
  let used = 0;
  for (const passage of passages) {
    const block = [frame.cOpen, ...encode(`[${used + 1}] ${passage.title}: ${passage.text}`), frame.cClose];
    if (ids.length + block.length + 1 > limit) break;
    ids.push(...block);
    used += 1;
  }
  ids.push(eos);
  return { ids, used };
}
