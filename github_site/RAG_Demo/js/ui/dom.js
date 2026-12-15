// Small DOM helpers shared by the page's views.

/** The element with this id. */
export const byId = (id) => document.getElementById(id);

/** A new element, with an optional class name and text. */
export function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** A link that opens in a new tab. */
export function externalLink(text, href, className = '') {
  const link = element('a', className, text);
  link.href = href;
  link.target = '_blank';
  link.rel = 'noopener';
  return link;
}
