// Theme definitions for Warm Lambda AI UI
// Export a map of theme names to CSS variable values.
// These variables are used by Tailwind (via `@apply` with custom utility classes) and Plotly.

export const themes = {
  light: {
    '--color-bg': '#f9fafb', // surface 0
    '--color-surface-0': '#ffffff',
    '--color-surface-1': '#f3f4f6',
    '--color-surface-2': '#e5e7eb',
    '--color-neutral-100': '#111827',
    '--color-neutral-200': '#374151',
    '--color-neutral-300': '#4b5563',
    '--color-neutral-400': '#6b7280',
    '--color-neutral-500': '#9ca3af',
    '--color-accent': '#3b82f6', // blue-500
    '--color-good': '#10b981', // green-500
    '--color-warn': '#f59e0b', // amber-500
  },
  dark: {
    '--color-bg': '#111827', // surface 0 (dark)
    '--color-surface-0': '#111827',
    '--color-surface-1': '#1f2937',
    '--color-surface-2': '#374151',
    '--color-neutral-100': '#f9fafb',
    '--color-neutral-200': '#e5e7eb',
    '--color-neutral-300': '#d1d5db',
    '--color-neutral-400': '#9ca3af',
    '--color-neutral-500': '#6b7280',
    '--color-accent': '#6c8cff', // custom blue
    '--color-good': '#34d399', // teal‑400
    '--color-warn': '#f87171', // rose‑400
  },
  solar: {
    '--color-bg': '#fffbeb', // warm light background
    '--color-surface-0': '#fff7e6',
    '--color-surface-1': '#fde68a', // amber-200
    '--color-surface-2': '#fcd34d', // amber-300
    '--color-neutral-100': '#7c2d12', // brown‑900
    '--color-neutral-200': '#b45309', // orange‑800
    '--color-neutral-300': '#f59e0b', // amber‑500
    '--color-neutral-400': '#fbbf24', // amber‑400
    '--color-neutral-500': '#fde047', // yellow‑300
    '--color-accent': '#ea580c', // orange‑600
    '--color-good': '#10b981', // green‑500
    '--color-warn': '#ef4444', // red‑500
  },
};

// Helper to apply theme variables to the root element
export const applyTheme = (themeName) => {
  const root = document.documentElement;
  const theme = themes[themeName];
  if (!theme) return;
  Object.entries(theme).forEach(([varName, value]) => {
    root.style.setProperty(varName, value);
  });
  // Persist selection
  localStorage.setItem('warmLambdaTheme', themeName);
};

export const getStoredTheme = () => {
  return localStorage.getItem('warmLambdaTheme') || 'dark';
};
