// The guide in a dialog, opened at a page. Only where the browser can show a PDF inside a
// credentialless frame (which the cross-origin isolated page needs) and the screen is wide enough.

import { byId, element } from './dom.js';

const guideUrl = () => byId('open-pdf').href;

export const pageUrl = (page) => `${guideUrl()}#page=${page}`;

export const canEmbedGuide = () => navigator.pdfViewerEnabled && 'credentialless' in HTMLIFrameElement.prototype && innerWidth > 800;

export function openGuide(page) {
  const frame = element('iframe');
  frame.credentialless = true;
  frame.title = 'The guide';
  frame.src = page ? pageUrl(page) : guideUrl();
  byId('reader-frame').replaceChildren(frame);
  byId('reader').showModal();
}

/** Empties the dialog when it closes, so the PDF does not keep running. */
export function setUpReader() {
  byId('reader').onclose = () => byId('reader-frame').replaceChildren();
}
