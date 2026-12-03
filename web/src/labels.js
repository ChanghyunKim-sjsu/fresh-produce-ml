// Display names and the fixed colour of each freshness stage (same as the figures).
export const STAGES = {
  fresh: { name: 'Fresh', color: '#2a78d6' },
  semi_fresh: { name: 'Semi-fresh', color: '#eb6834' },
  rotten: { name: 'Rotten', color: '#1baf7a' },
};

export const PRODUCE = [
  'banana', 'bittermelon', 'cucumber', 'eggplant', 'orange', 'papaya', 'pineapple', 'tomato',
];

export const title = (name) => STAGES[name]?.name ?? name.charAt(0).toUpperCase() + name.slice(1);

export const percent = (value) => `${Math.round(value * 100)}%`;

export const score = (value) => (value == null ? '–' : value.toFixed(3));
