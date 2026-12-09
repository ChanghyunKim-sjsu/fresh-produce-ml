// Small building blocks that keep a page readable: tabs, a "plain words" box and a
// "details" fold-out, so each page starts simple and the technical part is one click away.
import { useEffect, useRef, useState } from 'react';
import { reducedMotion } from './motion.js';

// The address is #/page/tab, so a tab can be linked to.
const tabFromAddress = () => window.location.hash.split('/')[2];

/** Tabs for one page. `render(activeId)` returns the content of the chosen tab. */
export function Tabs({ page, tabs, render }) {
  const known = (id) => tabs.some((tab) => tab.id === id);
  const start = () => (known(tabFromAddress()) ? tabFromAddress() : tabs[0].id);
  const [active, setActive] = useState(start);
  const list = useRef(null);

  useEffect(() => {
    const follow = () => setActive(start());
    window.addEventListener('hashchange', follow);
    return () => window.removeEventListener('hashchange', follow);
    // The tab list never changes while the page is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function choose(id) {
    setActive(id);
    window.history.replaceState(null, '', `#/${page}/${id}`);
    // A long tab may have been scrolled; start the new one at its top.
    if (list.current.getBoundingClientRect().top < 56) {
      list.current.scrollIntoView({ block: 'start', behavior: reducedMotion() ? 'auto' : 'smooth' });
    }
  }

  function onKeyDown(event, index) {
    const steps = { ArrowRight: 1, ArrowLeft: -1 };
    let next;
    if (event.key in steps) next = (index + steps[event.key] + tabs.length) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    choose(tabs[next].id);
    list.current.children[next].focus();
  }

  return (
    <>
      <div className="tabs" role="tablist" aria-label="Sections" ref={list}>
        {tabs.map((tab, index) => (
          <button
            key={tab.id}
            id={`tab-${tab.id}`}
            type="button"
            role="tab"
            aria-selected={tab.id === active}
            aria-controls={`panel-${tab.id}`}
            tabIndex={tab.id === active ? 0 : -1}
            onClick={() => choose(tab.id)}
            onKeyDown={(event) => onKeyDown(event, index)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      <div
        key={active}
        className="tabpanel"
        role="tabpanel"
        id={`panel-${active}`}
        aria-labelledby={`tab-${active}`}
      >
        {render(active)}
      </div>
    </>
  );
}

/** A short answer in everyday words, shown before any numbers. */
export function Plain({ title = 'In plain words', children }) {
  return (
    <aside className="plain">
      <strong>{title}</strong>
      {children}
    </aside>
  );
}

/** Technical detail that stays folded until someone asks for it. */
export function More({ summary, children }) {
  return (
    <details className="more">
      <summary>{summary}</summary>
      <div className="more-body">{children}</div>
    </details>
  );
}
