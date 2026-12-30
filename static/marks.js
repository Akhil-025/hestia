/* A mark for each god: the shape it has on the big screen (static/gods.js), cut out of its own colour.
   Marks.of('pluto') gives an element; its size comes from the page's style. */
const Marks = (() => {
  const INK = {
    hestia: ['#ff9d4d', '<path d="M25 5c3 8-9 12-9 23 0 3 1 6 3 8-6-1-9-5-9-9-3 9 3 17 14 17s17-8 14-17c-2-5-5-7-5-12-3 2-4 5-4 8-2-6 0-12-4-18z"/>'],
    hephaestus: ['#ff6238', '<path fill-rule="evenodd" d="M20 4h8l1 6 4 2 5-4 6 6-4 5 2 4 6 1v8l-6 1-2 4 4 5-6 6-5-4-4 2-1 6h-8l-1-6-4-2-5 4-6-6 4-5-2-4-6-1v-8l6-1 2-4-4-5 6-6 5 4 4-2zM24 17a8 8 0 1 0 0 16 8 8 0 0 0 0-16z"/>'],
    pluto: ['#f5cb45', '<path fill-rule="evenodd" d="M24 3a21 21 0 1 1 0 42 21 21 0 0 1 0-42zM15 13v4h7c2 0 3 1 4 3H15v4h11c-1 2-3 3-5 3h-6v4l12 9h6L21 31c5 0 9-3 9-7h4v-4h-4c0-1-1-2-1-3h5v-4z"/>'],
    apollo: ['#ff7590', '<path d="M24 43C10 32 4 25 4 16 4 9 9 5 14 5c5 0 8 3 10 7 2-4 5-7 10-7 5 0 10 4 10 11 0 9-6 16-20 27z"/>'],
    chronos: ['#93b9ff', '<path fill-rule="evenodd" d="M9 4h30v6h-3c0 7-4 11-8 14 4 3 8 7 8 14h3v6H9v-6h3c0-7 4-11 8-14-4-3-8-7-8-14H9zm8 7c1 3 3 6 7 8 4-2 6-5 7-8zm7 17c-4 3-6 6-7 9h14c-1-3-3-6-7-9z"/>'],
    mnemosyne: ['#b99cff', '<path d="M22 12h4v9l8 5-2 4-8-5-8 5-2-4 8-5z"/><circle cx="24" cy="9" r="6"/><circle cx="10" cy="33" r="7"/><circle cx="38" cy="33" r="7"/><circle cx="24" cy="24" r="5"/><path d="M12 35h24v4H12z"/>'],
    athena: ['#a3d8ee', '<path d="M4 9c7-2 13-1 18 3v29c-5-4-11-5-18-3zM44 9c-7-2-13-1-18 3v29c5-4 11-5 18-3z"/>'],
    artemis: ['#8fe36c', '<path fill-rule="evenodd" d="M24 3a21 21 0 1 1 0 42 21 21 0 0 1 0-42zm0 7a14 14 0 1 0 0 28 14 14 0 0 0 0-28z"/><circle cx="24" cy="24" r="8"/>'],
    hermes: ['#54c6ff', '<path d="M4 11h40L24 27z"/><path d="M4 16l20 16 20-16v22H4z"/>'],
    prometheus: ['#2fe3c3', '<path fill-rule="evenodd" d="M24 3a21 21 0 1 1 0 42 21 21 0 0 1 0-42zm-2 6c-3 3-5 7-6 12h6zm4 0v12h6c-1-5-3-9-6-12zM16 25c1 5 3 11 6 14V25zm10 0v14c3-3 5-9 6-14zM14 11c-3 2-5 6-6 10h4c0-4 1-7 2-10zm20 0c1 3 2 6 2 10h4c-1-4-3-8-6-10zM8 25c1 5 3 9 7 11-2-3-3-7-3-11zm28 0c0 4-1 8-3 11 4-2 6-6 7-11z"/>'],
    iris: ['#ff92ec', '<path fill-rule="evenodd" d="M2 24C8 14 15 9 24 9s16 5 22 15c-6 10-13 15-22 15S8 34 2 24zm22-10a10 10 0 1 0 0 20 10 10 0 0 0 0-20z"/><circle cx="24" cy="24" r="6"/>'],
    orpheus: ['#cb84ff', '<path d="M17 7l24-4v30a8 7 0 1 1-5-6V13l-14 3v21a8 7 0 1 1-5-6z"/>'],
    dionysus: ['#ec5c94', '<path d="M3 12h42c-1 11-8 18-17 19v6c4 0 8 2 9 6H11c1-4 5-6 9-6v-6C11 30 4 23 3 12z"/><path d="M8 5h32v4H8z"/>'],
    demeter: ['#d6d650', '<path d="M22 20h4v25h-4z"/><path d="M24 2c4 4 4 9 0 13-4-4-4-9 0-13zM22 23c-6 0-9-3-9-9 6 0 9 3 9 9zM26 23c6 0 9-3 9-9-6 0-9 3-9 9zM22 35c-6 0-10-4-10-10 6 0 10 4 10 10zM26 35c6 0 10-4 10-10-6 0-10 4-10 10z"/>'],
    charon: ['#8297ff', '<path d="M22 3h4v28h-4z"/><path d="M29 7c8 5 11 12 11 20H29zM19 12c-5 4-8 9-9 15h9z"/><path d="M3 32h42c-2 7-6 11-12 12H15C9 43 5 39 3 32z"/>'],
    aeolus: ['#c2f0ff', '<path fill-rule="evenodd" d="M24 4l21 19-4 4-2-2v18H9V25l-2 2-4-4zm-5 25v14h10V29z"/>'],
    tethys: ['#4da5ff', '<path fill-rule="evenodd" d="M7 8h34v25H7zm5 5v15h24V13z"/><path d="M2 36h44c0 3-2 5-5 5H7c-3 0-5-2-5-5z"/>'],
    soteria: ['#5fe69d', '<path fill-rule="evenodd" d="M24 3l18 6v14c0 11-7 18-18 22C13 41 6 34 6 23V9zm-3 12v6h-6v6h6v8h6v-8h6v-6h-6v-6z"/>'],
    ares: ['#ff5050', '<path d="M11 5h6v5h4V5h6v5h4V5h6v12l-4 4v14H15V21l-4-4z"/><path d="M9 38h30v6H9z"/>'],
    metis: ['#ece5d2', '<path d="M41 3C26 5 14 14 11 29l4 4C30 30 39 18 41 3z"/><path d="M10 32l5 5-9 8-3-1z"/><path d="M20 41h22v4H20z"/>'],
    oracle: ['#a9aeff', '<path fill-rule="evenodd" d="M24 3a17 17 0 1 1 0 34 17 17 0 0 1 0-34zm-1 6c-6 0-10 4-10 10h4c0-4 2-6 6-6z"/><path d="M12 39h24l4 6H8z"/>'],
    hecate: ['#d9b8ff', '<path fill-rule="evenodd" d="M24 3a11 11 0 0 1 3 21.600V29h7v5h-7v3h7v6h-7v2h-6V24.600A11 11 0 0 1 24 3zm0 6a5 5 0 1 0 0 10 5 5 0 0 0 0-10z"/>'],
  };
  function of(name) {
    const key = String(name || '').toLowerCase(), [colour, shape] = INK[key] || INK.hestia, s = document.createElement('span');
    s.className = 'mark'; s.setAttribute('aria-hidden', 'true'); s.style.setProperty('--god', colour);
    s.innerHTML = '<svg viewBox="0 0 48 48">' + shape + '</svg>';
    return s;
  }
  return { of, INK };
})();
