// The [n] citations in an answer. Only single-digit numbers of a retrieved passage (1 to `count`)
// are citations; anything else, such as "[0]" or "[7]" with five passages, stays plain text.

const CITATION = /(\[\d\])/;
const NUMBER = /^\[(\d)\]$/;

/** The answer split into text and citations: [{ text } | { cite: n }, ...], in order. */
export function citationParts(text, count) {
  return text.split(CITATION).map((part) => {
    const match = NUMBER.exec(part);
    const n = match ? Number(match[1]) : 0;
    return n >= 1 && n <= count ? { cite: n } : { text: part };
  });
}
