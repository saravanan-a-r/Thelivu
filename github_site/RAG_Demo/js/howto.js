// The "How it works" animation: four SVG scenes in index.html, played in a silent loop like a video.
// It pauses off screen and in a background tab; with reduced motion it shows each scene still, step by step.

const SCENES = [
  { ms: 5200, title: 'Split the document into passages', text: 'The document is cut into short passages of whole sentences.' },
  { ms: 5000, title: 'Embed every passage, once', text: 'Thelivu-750M with the embedding adapter turns each passage into a vector, kept in an index.' },
  { ms: 4800, title: 'Find the closest passages', text: 'Your question becomes a vector too, and the passages closest to it are retrieved.' },
  { ms: 6400, title: 'Write the answer, with citations', text: 'Thelivu-750M with the answering adapter writes the answer from those passages and cites each one.' },
];

const root = document.getElementById('howto');
const scenes = [...root.querySelectorAll('.scene')];
const steps = [...root.querySelectorAll('#howto-steps button')];
const pause = document.getElementById('howto-pause');
const still = matchMedia('(prefers-reduced-motion: reduce)');

let current = 0;
let timer = null;
let userPaused = still.matches;
let visible = true;

function show(index) {
  current = index;
  scenes.forEach((scene, i) => {
    scene.classList.remove('on');
    if (i === index) {
      void scene.getBoundingClientRect(); // restart the scene's entrance animations
      scene.classList.add('on');
    }
  });
  steps.forEach((step, i) => {
    step.classList.toggle('active', i === index);
    step.classList.toggle('seen', i < index);
    step.setAttribute('aria-current', i === index ? 'step' : 'false');
    step.style.setProperty('--t', `${SCENES[i].ms}ms`);
  });
  document.getElementById('howto-title').textContent = SCENES[index].title;
  document.getElementById('howto-text').textContent = SCENES[index].text;
  schedule();
}

function playing() {
  return !userPaused && visible && !document.hidden;
}

function schedule() {
  clearTimeout(timer);
  root.classList.toggle('paused', !playing());
  if (playing()) timer = setTimeout(() => show((current + 1) % scenes.length), SCENES[current].ms);
}

steps.forEach((step, i) => {
  step.onclick = () => show(i);
});
pause.onclick = () => {
  userPaused = !userPaused;
  pause.textContent = userPaused ? 'Play' : 'Pause';
  pause.setAttribute('aria-label', userPaused ? 'Play the animation' : 'Pause the animation');
  if (userPaused) schedule();
  else show(current);
};
if (userPaused) {
  pause.textContent = 'Play';
  pause.setAttribute('aria-label', 'Play the animation');
}
new IntersectionObserver(([entry]) => {
  const was = playing();
  visible = entry.isIntersecting;
  if (!was && playing()) show(current);
  else schedule();
}).observe(root);
document.addEventListener('visibilitychange', () => (playing() ? show(current) : schedule()));

show(0);
