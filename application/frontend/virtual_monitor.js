// Software-only vital-sign simulation. No hardware or model output enters this stream.
const STEP = 0.01;
const LENGTH = 800;
const TWO_PI = 2 * Math.PI;
const gaussian = (phase, center, spread) => Math.exp(-(((phase - center) / spread) ** 2));
const rows = [
  ['ECG', '#75e58b'],
  ['PLETH', '#69dbe7'],
  ['RESP', '#e4d36b'],
];

export function createVirtualMonitor(random = Math.random) {
  const traces = rows.map(() => new Float32Array(LENGTH));
  const initial = [78, 98, 16, 118, 76, 36.8];
  const lower = [69, 96.8, 13, 110, 69, 36.6];
  const upper = [86, 99.7, 19, 125, 82, 37.1];
  const values = [...initial];
  const target = [...initial];
  const beats = [];
  let cursor = 0;
  let t = 0;
  let beatPhase = 0;
  let respirationPhase = 0;
  let lastBeat = 0;
  let nextVariation = 1;
  let pending = 0;

  function advanceOneSample() {
    t += STEP;
    if (t >= nextVariation) {
      target.forEach((_, index) => {
        target[index] = lower[index] + random() * (upper[index] - lower[index]);
      });
      nextVariation = t + 2.5 + 2 * random();
    }
    values.forEach((value, index) => {
      const speed = index === 5 ? 0.21 : 0.55;
      values[index] += (target[index] - value) * speed * STEP;
    });

    const breathing = Math.sin(TWO_PI * respirationPhase);
    beatPhase += STEP * (values[0] + 1.7 * breathing) / 60;
    if (beatPhase >= 1) {
      beatPhase -= 1;
      beats.push(t - lastBeat);
      if (beats.length > 4) beats.shift();
      lastBeat = t;
    }
    respirationPhase = (respirationPhase + STEP * values[2] / 60) % 1;

    // The ECG and pulse trace both follow the same heartbeat clock.
    const p = beatPhase;
    const ecg = 0.14 * gaussian(p, 0.16, 0.045) - 0.18 * gaussian(p, 0.36, 0.020) +
      0.94 * gaussian(p, 0.40, 0.017) - 0.26 * gaussian(p, 0.44, 0.030) +
      0.24 * gaussian(p, 0.65, 0.081);
    const pulsePhase = (p + 0.92) % 1;
    const pulse = (0.45 + values[1] / 300) * Math.max(0, Math.sin(Math.PI * pulsePhase)) ** 3 -
      0.085 * gaussian(pulsePhase, 0.72, 0.040);
    traces[0][cursor] = ecg + 0.038 * breathing + 0.023 * (random() - 0.5);
    traces[1][cursor] = pulse - 0.23;
    traces[2][cursor] = 0.50 * breathing + 0.045 * Math.sin(t * 0.9);
    cursor = (cursor + 1) % LENGTH;
  }

  for (let index = 0; index < LENGTH; index++) advanceOneSample();

  return {
    advance(seconds) {
      pending += Math.max(0, Math.min(0.25, seconds));
      while (pending >= STEP) {
        advanceOneSample();
        pending -= STEP;
      }
    },
    readings() {
      const pulse = beats.length ? 60 * beats.length / beats.reduce((sum, interval) => sum + interval, 0) : values[0];
      return {
        pulse: Math.round(pulse),
        spo2: values[1].toFixed(1),
        respiration: Math.round(values[2]),
        pressure: `${Math.round(values[3])}/${Math.round(values[4])}`,
        temperature: values[5].toFixed(1),
      };
    },
    draw(canvas) {
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const density = window.devicePixelRatio || 1;
      const pixelWidth = Math.round(width * density);
      const pixelHeight = Math.round(height * density);
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
      const ctx = canvas.getContext('2d');
      const rowHeight = height / rows.length;
      ctx.setTransform(density, 0, 0, density, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.strokeStyle = '#202923';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 0; x < width; x += width / 16) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      for (let y = 0; y < height; y += rowHeight / 4) {
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
      }
      ctx.stroke();
      const columns = Math.min(width, LENGTH);
      rows.forEach(([label, color], index) => {
        const top = index * rowHeight;
        ctx.fillStyle = color;
        ctx.font = '11px monospace';
        ctx.fillText(label, 10, top + 15);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.55;
        ctx.beginPath();
        for (let column = 0; column < columns; column++) {
          const x = width * column / Math.max(1, columns - 1);
          const offset = Math.floor((LENGTH - 1) * column / Math.max(1, columns - 1));
          const y = top + rowHeight * 0.64 - traces[index][(cursor + offset) % LENGTH] * rowHeight * 0.44;
          if (column === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      });
    },
  };
}
