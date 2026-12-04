/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["IBM Plex Mono", "Menlo", "monospace"],
      },
      colors: {
        surface: {
          0: "#111113",
          1: "#19191b",
          2: "#222225",
          3: "#2b2b2f",
          4: "#35353a",
        },
        accent: "#6c8cff",
        good: "#34d399",
        warn: "#fbbf24",
        bad: "#f87171",
      },
      borderRadius: {
        card: "10px",
      },
    },
  },
  plugins: [],
};
