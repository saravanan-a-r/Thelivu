// "Beat the librarian": something to do while 460 MB arrive. The questions and the
// model's picks were computed with the real model when the catalogue was built.

const $ = (id) => document.getElementById(id);

export function startQuiz(quiz) {
  let index = 0;
  let you = 0;
  let librarian = 0;
  let played = 0;

  const showScore = () => {
    $('quiz-score').textContent = played ? `You ${you} · Librarian ${librarian} · after ${played}` : `${quiz.length} questions`;
  };

  function show() {
    const item = quiz[index];
    $('quiz-question').textContent = item.question;
    $('quiz-verdict').textContent = '';
    $('quiz-next').hidden = true;
    $('quiz-options').replaceChildren(
      ...item.options.map((option, choice) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'option';
        button.textContent = option;
        button.addEventListener('click', () => answer(choice));
        return button;
      }),
    );
    showScore();
  }

  function answer(choice) {
    const item = quiz[index];
    const buttons = [...$('quiz-options').children];
    buttons.forEach((button, i) => {
      button.disabled = true;
      button.classList.toggle('right', i === item.answer);
      button.classList.toggle('wrong', i === choice && i !== item.answer);
      if (i === item.model) button.dataset.librarian = 'librarian’s pick';
    });
    const gotIt = choice === item.answer;
    const modelGotIt = item.model === item.answer;
    you += gotIt;
    librarian += modelGotIt;
    played += 1;
    $('quiz-verdict').textContent = gotIt
      ? modelGotIt ? 'Both right. A respectful nod across the desk.' : 'You win this one. The librarian blames the lighting.'
      : modelGotIt ? 'The librarian got it. It has read this guide more than once.' : 'You both missed. We shall never speak of it.';
    $('quiz-next').hidden = false;
    $('quiz-next').textContent = index === quiz.length - 1 ? 'Play again ↻' : 'Next question →';
    showScore();
  }

  $('quiz-next').onclick = () => {
    index = (index + 1) % quiz.length;
    if (index === 0) you = librarian = played = 0;
    show();
  };
  show();
}
