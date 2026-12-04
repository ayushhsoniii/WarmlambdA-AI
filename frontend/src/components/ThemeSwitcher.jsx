import React, { useState, useEffect } from 'react';
import { applyTheme, getStoredTheme } from '../theme.js';
import { Sun, Moon, Droplet } from 'lucide-react';

export default function ThemeSwitcher() {
  const [theme, setTheme] = useState(getStoredTheme());

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  const icons = {
    light: <Sun className="h-4 w-4" />, 
    dark: <Moon className="h-4 w-4" />, 
    solar: <Droplet className="h-4 w-4" />, 
  };

  const handleChange = (e) => {
    const newTheme = e.target.value;
    setTheme(newTheme);
  };

  return (
    <select
      value={theme}
      onChange={handleChange}
      className="bg-surface-1 border border-white/[0.04] rounded-md p-1 text-sm focus:outline-none focus:ring-2 focus:ring-accent"
      aria-label="Select UI theme"
    >
      <option value="light">Light</option>
      <option value="dark">Dark</option>
      <option value="solar">Solar</option>
    </select>
  );
}
