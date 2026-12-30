/* The fire of the voice chat: the same figure of characters as on the big screen (static/gods.js), leaning into the voice it hears. */
const Hearth = (() => {
  const MODE = { listening: 'listening', hearing: 'hearing', thinking: 'thinking', speaking: 'speaking', waiting: 'waiting', muted: 'muted', idle: 'idle' };
  function create(canvas) {
    const stage = Gods.stage(canvas, { rows: 44 });
    return { draw(state, level) { stage.mode(MODE[state] || 'listening'); stage.level(level); } };
  }
  return { create, states: Object.keys(MODE) };
})();
