// The start-up screen shown while the vector index and the inference engine load with the page.

import { byId } from './dom.js';

const LEAVE_MS = 450; // the screen's fade-out in style.css

export const bootScreen = {
  /** The start-up progress bar and its line of text. */
  progress(fraction, text) {
    byId('boot-progress').value = fraction;
    byId('boot-step').textContent = text;
  },

  step(text) {
    byId('boot-step').textContent = text;
  },

  fail(message) {
    byId('boot-progress').hidden = true;
    byId('boot-step').hidden = true;
    byId('boot-error-text').textContent = `The demo could not load: ${message}`;
    byId('boot-error').hidden = false;
  },

  leave() {
    const screen = byId('boot');
    screen.classList.add('leaving');
    setTimeout(() => screen.remove(), LEAVE_MS);
  },

  onRetry(handler) {
    byId('boot-retry').onclick = handler;
  },
};
