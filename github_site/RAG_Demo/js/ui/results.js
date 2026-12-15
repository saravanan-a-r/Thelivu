// "Step 2. Ask a question": the three stages, the retrieved passages and the answer.

import { citationParts } from '../lib/citations.js';
import { byId, element, externalLink } from './dom.js';
import { canEmbedGuide, openGuide, pageUrl } from './reader.js';

/** One of the stages: 'embed', 'retrieve' or 'generate'. */
export function stage(name, state, note) {
  const item = byId(`stage-${name}`);
  item.dataset.state = state;
  item.querySelector('em').textContent = note;
}

/** A new question: placeholders for the passages, every stage waiting. */
export function startResult(question, topK) {
  byId('ask-error').hidden = true;
  byId('result').hidden = false;
  byId('answer').hidden = true;
  byId('passages-note').hidden = true;
  byId('passages').replaceChildren(...Array.from({ length: topK }, () => element('li', 'passage placeholder')));
  byId('asked').textContent = `“${question}”`;
  stage('embed', 'busy', 'Running the model…');
  stage('retrieve', 'waiting', 'Waiting');
  stage('generate', 'waiting', 'Waiting');
  byId('result').scrollIntoView({ block: 'start' });
}

export function showError(message) {
  byId('ask-error').textContent = message;
  byId('ask-error').hidden = false;
}

export function showPassages(catalogue, { scores, top }) {
  byId('passages').replaceChildren(...top.map((index, position) => passageItem(catalogue.chunks[index], scores[index], position)));
  byId('passages-note').hidden = false;
  byId('passages').scrollTop = 0;
}

function passageItem(chunk, score, position) {
  const item = element('li', 'passage');
  item.id = `passage-${position + 1}`;
  item.style.animationDelay = `${position * 60}ms`;

  const head = element('div', 'passage-head');
  const meta = element('span', 'meta');
  const similarity = element('span', 'similarity');
  const meter = element('span', 'meter');
  meter.style.setProperty('--score', Math.max(0, Math.min(1, score)));
  similarity.append(meter, element('span', '', score.toFixed(3)));
  similarity.title = 'Cosine similarity between the question and this passage';
  meta.append(externalLink(`Page ${chunk.page} ↗`, pageUrl(chunk.page)));
  if (canEmbedGuide()) {
    const view = element('button', '', 'View here');
    view.type = 'button';
    view.onclick = () => openGuide(chunk.page);
    meta.append(view);
  }
  head.append(element('span', 'rank', String(position + 1)), element('span', 'crumb', chunk.section.slice(-2).join(' › ')), similarity);
  const text = element('p', 'passage-text clamped', chunk.text);
  const more = element('button', 'more', 'Show more');
  more.type = 'button';
  more.onclick = () => {
    more.textContent = text.classList.toggle('clamped') ? 'Show more' : 'Show less';
  };
  meta.prepend(more);
  item.append(head, text, meta);
  return item;
}

/** Answer text, with [1]-style citations turned into links to the passages. */
export function writeInto(node, text, topK) {
  node.replaceChildren(
    ...citationParts(text, topK).map((part) => {
      if (part.cite === undefined) return document.createTextNode(part.text);
      const link = element('a', 'cite', String(part.cite));
      link.href = `#passage-${part.cite}`;
      return link;
    }),
  );
}

/** Replaces the answer panel's content with a title and one paragraph, and returns the paragraph. */
export function answerPanel(title, bodyClass, body, unavailable = false) {
  const panel = byId('answer');
  panel.hidden = false;
  panel.classList.toggle('unavailable', unavailable);
  panel.replaceChildren(element('h4', '', title), element('p', bodyClass, body));
  return panel.lastChild;
}

/** The paragraph the answer is being written into. */
export const answerBody = () => byId('answer').lastChild;

export function appendNote(text) {
  byId('answer').append(element('p', 'note', text));
}
