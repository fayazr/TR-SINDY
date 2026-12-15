  /* ---- subtle daylight scientific ambient bed in D major, ducked under the narrator ---- */
  const celesta = (w, B, f, v = 0.032, pan = 0) => bell(w, B, f, v, 1.3, pan);
  function compose(HL) {
    const PROG = [];
    const cyc = ['D', 'A', 'Bm', 'G'];
    for (let x = 0, i = 0; x < DUR + 4; x += 4 * BEAT, i++) PROG.push([x, cyc[i % 4]]);
    PROG.push([DUR + 9, null]);
    const H = harmony(PROG);
    // Warm soft pad across the tutorial
    H.pads(0, T_OUTRO, 0.011, 1300, false);
    // Gentle eighth-note arpeggio
    H.arp(T0.flow, T_OUTRO, BEAT / 2, 0.020, 0, [0, 2, 1, 3, 0, 2, 1, 3]);
    // Soft low root pulse on chord changes
    range(T0.flow, T_OUTRO, 4 * BEAT).forEach(x => {
      const k = H.chordAt(x);
      if (k) one(x, (w, B) => tone(w, B, { f: hz(ROOT[k]) / 2, f2: hz(ROOT[k]) / 2, v: 0.032 * MIX.bass, d: 2.0 }));
    });
    // Subtle rhythmic pulse during SINDy & Visualization
    range(T0.sindy, T0.export, 4 * BEAT).forEach(x => one(x, (w, B) => kick(w, B, 0.075)));
    // Clean outro resolution on D
    one(T_OUTRO, (w, B) => {
      impact(w, B, 0.18);
      CH.D.forEach((m, i) => celesta(w + i * 0.07, B, hz(m + 24), 0.04, (i - 1.5) * 0.3));
    });
    sus(T_OUTRO, DUR - T_OUTRO + 0.5, (w, B, off, rem) => pad(w, B, CH.D.map(hz), off, rem, 0.018, 1500, false));
    // Scene transition chimes
    let n = 0;
    for (const [t, kind] of HL) {
      if (t >= DUR || kind === 'end') continue;
      const f = hz(PENTA[(n++ * 3) % PENTA.length]);
      one(t, (w, B) => celesta(w, B, f * 2, 0.022, n % 2 ? 0.2 : -0.2));
    }
    KICKS.sort((x, y) => x - y);
    EV.sort((x, y) => x.t - y.t);
  }
