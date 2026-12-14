// The messages between the page (app.js) and the model worker (worker.js).
//
//   page -> worker   prepare { engine? } | load | ask { id, question }
//   worker -> page   engine { kind } | file { key, loaded, total, cached } | prepared { catalogue }
//                    | stage { text } | ready { device, catalogue }
//                    | embedded | results | writing | partial | answer   (each with the question's id)
//                    | error { during, id?, message }

/** Requests the page sends to the worker. */
export const REQUEST = Object.freeze({
  PREPARE: 'prepare',
  LOAD: 'load',
  ASK: 'ask',
});

/** Events the worker sends to the page. */
export const EVENT = Object.freeze({
  ENGINE: 'engine',
  FILE: 'file',
  PREPARED: 'prepared',
  STAGE: 'stage',
  READY: 'ready',
  EMBEDDED: 'embedded',
  RESULTS: 'results',
  WRITING: 'writing',
  PARTIAL: 'partial',
  ANSWER: 'answer',
  ERROR: 'error',
});
