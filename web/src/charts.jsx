// Small charts written for this dashboard: stat tiles, bars, a confusion matrix
// and a line chart. Every value can also be read as text, not only from colour.
import { useState } from 'react';
import { score, title } from './labels.js';
import { useCountUp, useSeen } from './motion.js';

export const BLUE = '#2a78d6';

/** A headline score that counts up when it first appears. */
export function Tile({ label, value, note }) {
  const [ref, seen] = useSeen();
  const shown = useCountUp(value ?? 0, seen);
  return (
    <div className="tile" ref={ref}>
      <span className="muted">{label}</span>
      <strong>{value == null ? '–' : score(shown)}</strong>
      <span className="muted">{note}</span>
    </div>
  );
}

/** Horizontal bars on a 0 to 1 scale. rows: [{id?, label, value, text?, color?}] */
export function Bars({ rows, wide = false }) {
  const [ref, seen] = useSeen();
  return (
    <ul className={`bars${wide ? ' wide' : ''}`} ref={ref}>
      {rows.map(({ id, label, value, text, color = BLUE }, i) => (
        <li key={id ?? label}>
          <span>{label}</span>
          <span className="track">
            <span style={{
              width: seen ? `${value * 100}%` : 0,
              background: color,
              transitionDelay: `${i * 60}ms`,
            }} />
          </span>
          <span className="number">{text ?? value.toFixed(3)}</span>
        </li>
      ))}
    </ul>
  );
}

/** Row-normalised confusion matrix: darker cells hold more of the true class. */
export function Confusion({ counts, labels, showCounts }) {
  return (
    <div className="scroll">
      <table className="confusion">
        <thead>
          <tr>
            <th scope="col">True ↓ / Predicted →</th>
            {labels.map((name) => <th key={name} scope="col">{title(name)}</th>)}
          </tr>
        </thead>
        <tbody>
          {counts.map((row, i) => {
            const total = row.reduce((sum, n) => sum + n, 0);
            return (
              <tr key={labels[i]}>
                <th scope="row">{title(labels[i])}</th>
                {row.map((count, j) => {
                  const share = total ? count / total : 0;
                  return (
                    <td
                      key={labels[j]}
                      title={`True ${title(labels[i])}, predicted ${title(labels[j])}: ${count} of ${total}`}
                      style={{
                        background: `color-mix(in oklab, #0d366b ${share * 100}%, #ffffff)`,
                        color: share > 0.45 ? '#ffffff' : '#191919',
                      }}
                    >
                      {total ? share.toFixed(2) : '–'}
                      {showCounts && total > 0 && <small>{count}</small>}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const WIDTH = 640;
const HEIGHT = 300;
const EDGE = { left: 42, right: 14, top: 10, bottom: 38 };

/**
 * Lines on a shared 0 to 1 vertical axis, with a crosshair read-out.
 * series: [{name, color, points: [[x, y | null]]}]; mark: optional x to flag.
 */
export function Lines({ series, xLabel, ticks, formatX = String, mark, markLabel }) {
  const [hover, setHover] = useState(null);
  const [ref, seen] = useSeen();
  const xs = [...new Set(series.flatMap((s) => s.points.map(([x]) => x)))].sort((a, b) => a - b);
  const [low, high] = [xs[0], xs[xs.length - 1]];
  const px = (x) => EDGE.left + ((x - low) / (high - low)) * (WIDTH - EDGE.left - EDGE.right);
  const py = (y) => HEIGHT - EDGE.bottom - y * (HEIGHT - EDGE.top - EDGE.bottom);
  const valueAt = (s, x) => s.points.find(([at]) => at === x)?.[1];

  function track(event) {
    const box = event.currentTarget.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * WIDTH;
    setHover(xs.reduce((best, x) => (Math.abs(px(x) - at) < Math.abs(px(best) - at) ? x : best)));
  }

  return (
    <div className={`lines${seen ? ' seen' : ''}`} ref={ref}>
      <div className="legend">
        {series.map((s) => (
          <span key={s.name}><span className="dot" style={{ background: s.color }} />{s.name}</span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`${series.map((s) => s.name).join(', ')} by ${xLabel}`}
        onPointerMove={track}
        onPointerLeave={() => setHover(null)}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((y) => (
          <g key={y}>
            <line x1={EDGE.left} x2={WIDTH - EDGE.right} y1={py(y)} y2={py(y)} className="grid" />
            <text x={EDGE.left - 6} y={py(y) + 4} textAnchor="end">{y}</text>
          </g>
        ))}
        {ticks.filter((x) => x >= low && x <= high).map((x) => (
          <text key={x} x={px(x)} y={HEIGHT - 20} textAnchor="middle">{formatX(x)}</text>
        ))}
        <text x={(WIDTH + EDGE.left) / 2} y={HEIGHT - 4} textAnchor="middle">{xLabel}</text>
        {mark != null && (
          <g>
            <line x1={px(mark)} x2={px(mark)} y1={py(0)} y2={py(1)} className="mark" />
            <text x={px(mark) + 5} y={py(0) - 6}>{markLabel}</text>
          </g>
        )}
        {series.map((s) => (
          <polyline
            key={s.name}
            className="series"
            pathLength="1"
            fill="none"
            stroke={s.color}
            strokeWidth="2"
            strokeLinejoin="round"
            points={s.points
              .filter(([, y]) => y != null)
              .map(([x, y]) => `${px(x)},${py(y)}`)
              .join(' ')}
          />
        ))}
        {hover != null && (
          <g>
            <line x1={px(hover)} x2={px(hover)} y1={py(0)} y2={py(1)} className="cross" />
            {series.map((s) => valueAt(s, hover) != null && (
              <circle key={s.name} cx={px(hover)} cy={py(valueAt(s, hover))} r="4" fill={s.color}
                stroke="#ffffff" strokeWidth="2" />
            ))}
          </g>
        )}
      </svg>
      <p className="readout">
        {hover == null
          ? 'Move over the chart to read values.'
          : `${xLabel} ${formatX(hover)}: ` + series
            .map((s) => `${s.name} ${valueAt(s, hover) == null ? '–' : valueAt(s, hover).toFixed(3)}`)
            .join(' · ')}
      </p>
    </div>
  );
}
