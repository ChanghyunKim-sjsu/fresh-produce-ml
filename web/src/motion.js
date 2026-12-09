// Two small animation helpers. Both stand still for people who ask their
// system to reduce motion.
import { useEffect, useRef, useState } from 'react';

export const reducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** [ref, seen]: seen turns true once the element has been on screen. */
export function useSeen() {
  const ref = useRef(null);
  const [seen, setSeen] = useState(reducedMotion);

  useEffect(() => {
    if (seen || !ref.current) return undefined;
    const watcher = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) setSeen(true);
    }, { threshold: 0.15 });
    watcher.observe(ref.current);
    return () => watcher.disconnect();
  }, [seen]);

  return [ref, seen];
}

/** Counts from 0 up to `target` once `run` is true. */
export function useCountUp(target, run = true, duration = 900) {
  const [value, setValue] = useState(() => (reducedMotion() ? target : 0));

  useEffect(() => {
    if (!run) return undefined;
    if (reducedMotion()) {
      setValue(target);
      return undefined;
    }
    const start = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      const t = Math.min(1, Math.max(0, (now - start) / duration));
      setValue(target * (1 - (1 - t) ** 3));
      if (t < 1) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [target, run, duration]);

  return value;
}
